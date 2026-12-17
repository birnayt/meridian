"""Fused chart steps for CUDA (2D, 3D, and general d <= 32) with continuous nu = 1 + w_iso kernel."""
from __future__ import annotations

import torch

from ._opt_cuda import _launch_ex

_SOURCE = r"""
constexpr int N = 512;

__device__ float average(float value, float* scratch) {
    const int i = threadIdx.x;
    scratch[i] = value;
    __syncthreads();
    for (int stride = N / 2; stride; stride /= 2) {
        if (i < stride) scratch[i] += scratch[i + stride];
        __syncthreads();
    }
    const float mean = scratch[0] / N;
    __syncthreads();
    return mean;
}

__device__ float distance2(float2 a, float2 b) {
    const float dx = a.x - b.x, dy = a.y - b.y;
    return dx * dx + dy * dy;
}

__device__ __forceinline__ float r_pow_m1(float r, float nu) {
    if (nu <= 1.0001f) return 1.f;
    if (nu >= 1.9999f) return r;
    return powf(fmaxf(r, 1e-12f), nu - 1.f);
}

extern "C" __global__ __launch_bounds__(N) void chart_nu(
    float2* positions, const long long* indices, const float* weights,
    const int* steps_arr, const float* w_iso_arr, const int k
) {
    __shared__ float2 initial[N], current[N], reverse[N];
    __shared__ float scratch[N];
    const int steps = steps_arr[blockIdx.x];
    if (steps <= 0) return;
    const float w_iso = w_iso_arr[blockIdx.x];
    const int i = threadIdx.x;
    const int row = blockIdx.x * N + i, first = row * k;
    const float frac = float(k) / N;
    const float nu = 1.f + w_iso;
    const float t_floor = 0.35f * (1.f - w_iso);
    const float lr_base = 0.15f + 0.35f * w_iso;
    const float att_mult = 1.f - 0.5f * w_iso;
    float2 z = positions[row];
    initial[i] = z;
    float log_h2 = logf(fmaxf(average(z.x*z.x + z.y*z.y, scratch) * frac, 1e-12f));
    const float log_k = logf(float(k));
    float count = 1.f;
    for (int t = 0; t < 6; ++t) {
        const float inverse = expf(-log_h2);
        float mass = 0.f, dq = 0.f;
        #pragma unroll 8
        for (int j = 0; j < N; ++j) {
            if (j != i) {
                const float r = distance2(z, initial[j]) * inverse;
                const float rp = r_pow_m1(r, nu);
                const float q = 1.f / (1.f + r * rp);
                mass += q;
                dq += q * (1.f - q);
            }
        }
        count = fmaxf(average(mass, scratch), 1e-6f);
        if (fabsf(log_k - logf(count)) < 0.02f) break;
        if (t < 5) {
            const float deriv = fmaxf(nu * average(dq, scratch) / count, 0.15f);
            const float step_h = fminf(fmaxf((log_k - logf(count)) / deriv, -2.5f), 2.5f);
            log_h2 += step_h;
        }
    }
    const float h2 = fmaxf(expf(log_h2), 1e-12f);
    const float h = sqrtf(h2);
    float mass = 0.f;
    for (int j = 0; j < k; ++j) {
        const float r = distance2(z, initial[indices[first + j]]) / h2;
        mass += 1.f / (1.f + r * r_pow_m1(r, nu));
    }
    const float excess = fmaxf((mass / k) * (N - 1) / count - 1.f, 0.f);
    const float tether_raw = frac / (excess * excess + frac);
    const float tether = t_floor + (1.f - t_floor) * tether_raw;
    __syncthreads();
    z.x /= h; z.y /= h;
    initial[i] = z;
    float mx = 0.f, my = 0.f, v = 0.f;
    for (int t = 0; t < steps; ++t) {
        current[i] = z;
        reverse[i] = make_float2(0.f, 0.f);
        __syncthreads();
        float ax = 0.f, ay = 0.f;
        for (int j = first; j < first + k; ++j) {
            const int target = indices[j];
            const float2 a = current[target];
            const float r = distance2(z, a);
            const float rp = r_pow_m1(r, nu);
            const float w = att_mult * weights[j] * rp / (1.f + r * rp);
            const float dx = w * (z.x - a.x), dy = w * (z.y - a.y);
            ax += dx; ay += dy;
            atomicAdd(&reverse[target].x, -dx);
            atomicAdd(&reverse[target].y, -dy);
        }
        float rpx = 0.f, rpy = 0.f, edx = 0.f, edy = 0.f, qsum = 0.f;
        #pragma unroll 8
        for (int j = 0; j < N; ++j) {
            const float2 a = current[j], b = initial[j];
            const float r = distance2(z, a), s = distance2(z, b);
            if (j != i) {
                const float rp = r_pow_m1(r, nu);
                const float q = 1.f / (1.f + r * rp);
                qsum += q;
                const float wr = rp * q * q;
                rpx += wr * (z.x - a.x);
                rpy += wr * (z.y - a.y);
            }
            const float we = 0.25f / (1.f + r);
            const float ue = 0.25f / (1.f + s);
            edx += we * (z.x - a.x) - ue * (z.x - b.x);
            edy += we * (z.y - a.y) - ue * (z.y - b.y);
        }
        const float z_mean = fmaxf(average(qsum, scratch), 1e-6f);
        const float rep_scale = (2.f - w_iso) / ((1.f - w_iso) * z_mean + w_iso * count);
        const float dx = ax + reverse[i].x - rep_scale * rpx - edx / count + tether * (z.x - initial[i].x);
        const float dy = ay + reverse[i].y - rep_scale * rpy - edy / count + tether * (z.y - initial[i].y);
        mx = .8f*mx + .2f*dx; my = .8f*my + .2f*dy;
        v = .95f*v + .05f*(dx*dx + dy*dy);
        const float u = float(t) / steps;
        const float step = lr_base * (1.f - u*u) / (sqrtf(v) + 1e-6f);
        z.x -= step*mx; z.y -= step*my;
    }
    positions[row] = make_float2(z.x*h, z.y*h);
}
"""

_SOURCE_3D = r"""
constexpr int N = 512;

__device__ float average3(float value, float* scratch) {
    const int i = threadIdx.x;
    scratch[i] = value;
    __syncthreads();
    for (int stride = N / 2; stride; stride /= 2) {
        if (i < stride) scratch[i] += scratch[i + stride];
        __syncthreads();
    }
    const float mean = scratch[0] / N;
    __syncthreads();
    return mean;
}

__device__ float distance2_3(float3 a, float3 b) {
    const float dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
    return dx * dx + dy * dy + dz * dz;
}

__device__ __forceinline__ float r_pow_m1_3(float r, float nu) {
    if (nu <= 1.0001f) return 1.f;
    if (nu >= 1.9999f) return r;
    return powf(fmaxf(r, 1e-12f), nu - 1.f);
}

extern "C" __global__ __launch_bounds__(N) void chart3d_nu(
    float3* positions, const long long* indices, const float* weights,
    const int* steps_arr, const float* w_iso_arr, const int k
) {
    __shared__ float3 initial[N], current[N], reverse[N];
    __shared__ float scratch[N];
    const int steps = steps_arr[blockIdx.x];
    if (steps <= 0) return;
    const float w_iso = w_iso_arr[blockIdx.x];
    const int i = threadIdx.x;
    const int row = blockIdx.x * N + i, first = row * k;
    const float frac = float(k) / N;
    const float nu = 1.f + w_iso;
    const float t_floor = 0.35f * (1.f - w_iso);
    const float lr_base = 0.15f + 0.35f * w_iso;
    const float att_mult = 1.f - 0.5f * w_iso;
    float3 z = positions[row];
    initial[i] = z;
    float log_h2 = logf(fmaxf(average3(z.x*z.x + z.y*z.y + z.z*z.z, scratch) * powf(frac, 2.f / 3.f), 1e-12f));
    const float log_k = logf(float(k));
    float count = 1.f;
    for (int t = 0; t < 6; ++t) {
        const float inverse = expf(-log_h2);
        float mass = 0.f, dq = 0.f;
        #pragma unroll 8
        for (int j = 0; j < N; ++j) {
            if (j != i) {
                const float r = distance2_3(z, initial[j]) * inverse;
                const float rp = r_pow_m1_3(r, nu);
                const float q = 1.f / (1.f + r * rp);
                mass += q;
                dq += q * (1.f - q);
            }
        }
        count = fmaxf(average3(mass, scratch), 1e-6f);
        if (fabsf(log_k - logf(count)) < 0.02f) break;
        if (t < 5) {
            const float deriv = fmaxf(nu * average3(dq, scratch) / count, 0.15f);
            const float step_h = fminf(fmaxf((log_k - logf(count)) / deriv, -2.5f), 2.5f);
            log_h2 += step_h;
        }
    }
    const float h2 = fmaxf(expf(log_h2), 1e-12f);
    const float h = sqrtf(h2);
    float mass = 0.f;
    for (int j = 0; j < k; ++j) {
        const float r = distance2_3(z, initial[indices[first + j]]) / h2;
        mass += 1.f / (1.f + r * r_pow_m1_3(r, nu));
    }
    const float excess = fmaxf((mass / k) * (N - 1) / count - 1.f, 0.f);
    const float tether_raw = frac / (excess * excess + frac);
    const float tether = t_floor + (1.f - t_floor) * tether_raw;
    __syncthreads();
    z.x /= h; z.y /= h; z.z /= h;
    initial[i] = z;
    float mx = 0.f, my = 0.f, mz = 0.f, v = 0.f;
    for (int t = 0; t < steps; ++t) {
        current[i] = z;
        reverse[i] = make_float3(0.f, 0.f, 0.f);
        __syncthreads();
        float ax = 0.f, ay = 0.f, az = 0.f;
        for (int j = first; j < first + k; ++j) {
            const int target = indices[j];
            const float3 a = current[target];
            const float r = distance2_3(z, a);
            const float rp = r_pow_m1_3(r, nu);
            const float w = att_mult * weights[j] * rp / (1.f + r * rp);
            const float dx = w * (z.x - a.x), dy = w * (z.y - a.y), dz = w * (z.z - a.z);
            ax += dx; ay += dy; az += dz;
            atomicAdd(&reverse[target].x, -dx);
            atomicAdd(&reverse[target].y, -dy);
            atomicAdd(&reverse[target].z, -dz);
        }
        float rpx = 0.f, rpy = 0.f, rpz = 0.f, edx = 0.f, edy = 0.f, edz = 0.f, qsum = 0.f;
        #pragma unroll 8
        for (int j = 0; j < N; ++j) {
            const float3 a = current[j], b = initial[j];
            const float r = distance2_3(z, a), s = distance2_3(z, b);
            if (j != i) {
                const float rp = r_pow_m1_3(r, nu);
                const float q = 1.f / (1.f + r * rp);
                qsum += q;
                const float wr = rp * q * q;
                rpx += wr * (z.x - a.x);
                rpy += wr * (z.y - a.y);
                rpz += wr * (z.z - a.z);
            }
            const float we = 0.25f / (1.f + r);
            const float ue = 0.25f / (1.f + s);
            edx += we * (z.x - a.x) - ue * (z.x - b.x);
            edy += we * (z.y - a.y) - ue * (z.y - b.y);
            edz += we * (z.z - a.z) - ue * (z.z - b.z);
        }
        const float z_mean = fmaxf(average3(qsum, scratch), 1e-6f);
        const float rep_scale = (2.f - w_iso) / ((1.f - w_iso) * z_mean + w_iso * count);
        const float dx = ax + reverse[i].x - rep_scale * rpx - edx / count + tether * (z.x - initial[i].x);
        const float dy = ay + reverse[i].y - rep_scale * rpy - edy / count + tether * (z.y - initial[i].y);
        const float dz = az + reverse[i].z - rep_scale * rpz - edz / count + tether * (z.z - initial[i].z);
        mx = .8f*mx + .2f*dx; my = .8f*my + .2f*dy; mz = .8f*mz + .2f*dz;
        v = .95f*v + .05f*(dx*dx + dy*dy + dz*dz);
        const float u = float(t) / steps;
        const float step = lr_base * (1.f - u*u) / (sqrtf(v) + 1e-6f);
        z.x -= step*mx; z.y -= step*my; z.z -= step*mz;
    }
    positions[row] = make_float3(z.x*h, z.y*h, z.z*h);
}
"""

_SOURCE_ND_TEMPLATE = r"""
constexpr int N = 512;
constexpr int D = __DIM__;
constexpr int TILE = 32;

__device__ float average_nd(float value, float* scratch) {
    const int i = threadIdx.x;
    scratch[i] = value;
    __syncthreads();
    for (int stride = N / 2; stride; stride /= 2) {
        if (i < stride) scratch[i] += scratch[i + stride];
        __syncthreads();
    }
    const float mean = scratch[0] / N;
    __syncthreads();
    return mean;
}

__device__ __forceinline__ float r_pow_m1_nd(float r, float nu) {
    if (nu <= 1.0001f) return 1.f;
    if (nu >= 1.9999f) return r;
    return powf(fmaxf(r, 1e-12f), nu - 1.f);
}

extern "C" __global__ __launch_bounds__(N) void chart_nd_nu(
    float* positions, float* work_cur, float* work_rev,
    const long long* indices, const float* weights,
    const int* steps_arr, const float* w_iso_arr, const int k
) {
    __shared__ float scratch[N];
    __shared__ float tile_a[TILE * D];
    __shared__ float tile_b[TILE * D];
    const int steps = steps_arr[blockIdx.x];
    if (steps <= 0) return;
    const float w_iso = w_iso_arr[blockIdx.x];
    const int i = threadIdx.x;
    const int base_blk = blockIdx.x * N;
    const int row = base_blk + i;
    const int first = row * k;
    const float frac = float(k) / N;
    const float nu = 1.f + w_iso;
    const float t_floor = 0.35f * (1.f - w_iso);
    const float lr_base = 0.15f + 0.35f * w_iso;
    const float att_mult = 1.f - 0.5f * w_iso;

    float z0[D], z[D], m[D];
    float z2 = 0.f;
    #pragma unroll
    for (int c = 0; c < D; ++c) {
        float val = positions[row * D + c];
        z0[c] = val; z[c] = val; m[c] = 0.f; z2 += val * val;
    }
    float log_h2 = logf(fmaxf(average_nd(z2, scratch) * powf(frac, 2.f / float(D)), 1e-12f));
    const float log_k = logf(float(k));
    float count = 1.f;
    for (int t = 0; t < 6; ++t) {
        const float inverse = expf(-log_h2);
        float mass = 0.f, dq = 0.f;
        for (int b = 0; b < N; b += TILE) {
            if (i < TILE) {
                const int src_row = (base_blk + b + i) * D;
                #pragma unroll
                for (int c = 0; c < D; ++c) tile_a[i * D + c] = positions[src_row + c];
            }
            __syncthreads();
            for (int tj = 0; tj < TILE; ++tj) {
                const int j = b + tj;
                if (j != i) {
                    float d2 = 0.f;
                    #pragma unroll
                    for (int c = 0; c < D; ++c) {
                        const float diff = z0[c] - tile_a[tj * D + c];
                        d2 += diff * diff;
                    }
                    const float r = d2 * inverse;
                    const float rp = r_pow_m1_nd(r, nu);
                    const float q = 1.f / (1.f + r * rp);
                    mass += q;
                    dq += q * (1.f - q);
                }
            }
            __syncthreads();
        }
        count = fmaxf(average_nd(mass, scratch), 1e-6f);
        if (fabsf(log_k - logf(count)) < 0.02f) break;
        if (t < 5) {
            const float deriv = fmaxf(nu * average_nd(dq, scratch) / count, 0.15f);
            const float step_h = fminf(fmaxf((log_k - logf(count)) / deriv, -2.5f), 2.5f);
            log_h2 += step_h;
        }
    }
    const float h2 = fmaxf(expf(log_h2), 1e-12f);
    const float h = sqrtf(h2);
    float mass_nb = 0.f;
    for (int j = 0; j < k; ++j) {
        const int tgt = base_blk + int(indices[first + j]);
        float d2 = 0.f;
        #pragma unroll
        for (int c = 0; c < D; ++c) {
            const float diff = z0[c] - positions[tgt * D + c];
            d2 += diff * diff;
        }
        const float r = d2 / h2;
        mass_nb += 1.f / (1.f + r * r_pow_m1_nd(r, nu));
    }
    const float excess = fmaxf((mass_nb / k) * (N - 1) / count - 1.f, 0.f);
    const float tether_raw = frac / (excess * excess + frac);
    const float tether = t_floor + (1.f - t_floor) * tether_raw;
    __syncthreads();
    const float inv_h = 1.f / h;
    #pragma unroll
    for (int c = 0; c < D; ++c) {
        z0[c] *= inv_h; z[c] = z0[c]; positions[row * D + c] = z0[c];
    }
    __syncthreads();

    float v = 0.f;
    for (int t = 0; t < steps; ++t) {
        #pragma unroll
        for (int c = 0; c < D; ++c) {
            work_cur[row * D + c] = z[c]; work_rev[row * D + c] = 0.f;
        }
        __syncthreads();
        float acc[D];
        #pragma unroll
        for (int c = 0; c < D; ++c) acc[c] = 0.f;
        for (int j = first; j < first + k; ++j) {
            const int tgt = base_blk + int(indices[j]);
            float r = 0.f; float diff[D];
            #pragma unroll
            for (int c = 0; c < D; ++c) {
                diff[c] = z[c] - work_cur[tgt * D + c];
                r += diff[c] * diff[c];
            }
            const float rp = r_pow_m1_nd(r, nu);
            const float w = att_mult * weights[j] * rp / (1.f + r * rp);
            #pragma unroll
            for (int c = 0; c < D; ++c) {
                const float g = w * diff[c];
                acc[c] += g;
                atomicAdd(&work_rev[tgt * D + c], -g);
            }
        }
        float rpf[D], edf[D];
        #pragma unroll
        for (int c = 0; c < D; ++c) { rpf[c] = 0.f; edf[c] = 0.f; }
        float qsum = 0.f;
        for (int b = 0; b < N; b += TILE) {
            if (i < TILE) {
                const int src_row = (base_blk + b + i) * D;
                #pragma unroll
                for (int c = 0; c < D; ++c) {
                    tile_a[i * D + c] = work_cur[src_row + c];
                    tile_b[i * D + c] = positions[src_row + c];
                }
            }
            __syncthreads();
            for (int tj = 0; tj < TILE; ++tj) {
                const int j = b + tj;
                float r = 0.f, s = 0.f;
                #pragma unroll
                for (int c = 0; c < D; ++c) {
                    const float da = z[c] - tile_a[tj * D + c];
                    const float db = z[c] - tile_b[tj * D + c];
                    r += da * da; s += db * db;
                }
                if (j != i) {
                    const float rp = r_pow_m1_nd(r, nu);
                    const float q = 1.f / (1.f + r * rp);
                    qsum += q;
                    const float wr = rp * q * q;
                    #pragma unroll
                    for (int c = 0; c < D; ++c) rpf[c] += wr * (z[c] - tile_a[tj * D + c]);
                }
                const float we = 0.25f / (1.f + r), ue = 0.25f / (1.f + s);
                #pragma unroll
                for (int c = 0; c < D; ++c) edf[c] += we * (z[c] - tile_a[tj * D + c]) - ue * (z[c] - tile_b[tj * D + c]);
            }
            __syncthreads();
        }
        const float z_mean = fmaxf(average_nd(qsum, scratch), 1e-6f);
        const float rep_scale = (2.f - w_iso) / ((1.f - w_iso) * z_mean + w_iso * count);
        float f2 = 0.f; float df[D];
        #pragma unroll
        for (int c = 0; c < D; ++c) {
            const float g = acc[c] + work_rev[row * D + c] - rep_scale * rpf[c] - edf[c] / count + tether * (z[c] - z0[c]);
            df[c] = g; f2 += g * g;
        }
        v = .95f * v + .05f * f2;
        const float u = float(t) / steps;
        const float step = lr_base * (1.f - u * u) / (sqrtf(v) + 1e-6f);
        #pragma unroll
        for (int c = 0; c < D; ++c) {
            m[c] = .8f * m[c] + .2f * df[c];
            z[c] -= step * m[c];
        }
    }
    #pragma unroll
    for (int c = 0; c < D; ++c) positions[row * D + c] = z[c] * h;
}
"""


def _prep_chart_vectors(groups: int, dev: torch.device, steps, w_iso):
    if isinstance(w_iso, torch.Tensor):
        w_t = w_iso.to(device=dev, dtype=torch.float32).clamp(0.0, 1.0).contiguous()
    else:
        w_t = torch.full((groups,), max(0.0, min(1.0, float(w_iso))), device=dev, dtype=torch.float32)
    if isinstance(steps, torch.Tensor):
        s_t = steps.to(device=dev, dtype=torch.int32).contiguous()
    else:
        s_t = torch.full((groups,), int(steps), device=dev, dtype=torch.int32)
    return s_t, w_t


def optimize_cuda(z, idx, weights, steps, w_iso=0.0):
    if z.shape[1:] != (512, 2):
        return False
    assert idx.shape == weights.shape
    assert idx.dtype == torch.int64 and z.dtype == weights.dtype == torch.float32
    s_t, w_t = _prep_chart_vectors(len(z), z.device, steps, w_iso)
    return _launch_ex(_SOURCE, b"chart_nu", (z, idx, weights, s_t, w_t), (int(idx.shape[-1]),),
                      len(z), 512, fast_math=True)


def optimize_cuda_3d(z, idx, weights, steps, w_iso=0.0):
    if z.shape[1:] != (512, 3):
        return False
    assert idx.shape == weights.shape
    assert idx.dtype == torch.int64 and z.dtype == weights.dtype == torch.float32
    s_t, w_t = _prep_chart_vectors(len(z), z.device, steps, w_iso)
    return _launch_ex(_SOURCE_3D, b"chart3d_nu", (z, idx, weights, s_t, w_t), (int(idx.shape[-1]),),
                      len(z), 512, fast_math=True)


def optimize_cuda_nd(z, idx, weights, steps, w_iso=0.0):
    d = int(z.shape[2])
    if not (4 <= d <= 32) or z.shape[1] != 512:
        return False
    assert idx.shape == weights.shape
    assert idx.dtype == torch.int64 and z.dtype == weights.dtype == torch.float32
    s_t, w_t = _prep_chart_vectors(len(z), z.device, steps, w_iso)
    work_cur = torch.empty_like(z)
    work_rev = torch.empty_like(z)
    src = _SOURCE_ND_TEMPLATE.replace("__DIM__", str(d))
    return _launch_ex(src, b"chart_nd_nu", (z, work_cur, work_rev, idx, weights, s_t, w_t),
                      (int(idx.shape[-1]),), len(z), 512, fast_math=True)
