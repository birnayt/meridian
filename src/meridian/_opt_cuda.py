"""Fused CUDA kernels for MERIDIAN GPU optimization loop (attraction, CIC mesh, LMC, Jacobs, Adam)."""
from __future__ import annotations

import ctypes
import numpy as np
import torch

from ._cuda import _checked, _compiled


_CUDA_DRIVER = None
_CUDA_UNAVAILABLE = False
_KERNEL_CACHE: dict[tuple[int, str, bytes, bool], object] = {}


def _get_driver():
    global _CUDA_DRIVER, _CUDA_UNAVAILABLE
    if _CUDA_DRIVER is not None:
        return _CUDA_DRIVER
    if _CUDA_UNAVAILABLE:
        return None
    try:
        from cuda.bindings import driver, nvrtc  # noqa: F401
        _CUDA_DRIVER = driver
        return driver
    except ImportError:
        _CUDA_UNAVAILABLE = True
        return None


def _launch_ex(source, name, tensors, scalars, blocks, threads, *, fast_math=False):
    """Launch CUDA kernel accepting int, float, or ctypes scalar arguments."""
    driver = _get_driver()
    if driver is None:
        return False
    dev = tensors[0].device
    dev_idx = dev.index
    if dev_idx is None:
        dev_idx = torch.cuda.current_device()
    kkey = (dev_idx, source, name, fast_math)
    kernel = _KERNEL_CACHE.get(kkey)
    if kernel is None:
        with torch.cuda.device(dev):
            _, kernel = _compiled(dev_idx, source, name, fast_math)
        _KERNEL_CACHE[kkey] = kernel
    args = [ctypes.c_void_p(t.data_ptr()) for t in tensors]
    for s in scalars:
        if isinstance(s, ctypes._SimpleCData):
            args.append(s)
        elif isinstance(s, float):
            args.append(ctypes.c_float(s))
        else:
            args.append(ctypes.c_int(s))
    arr_t = ctypes.c_void_p * len(args)
    ptrs = arr_t(*(ctypes.addressof(a) for a in args))
    with torch.cuda.device(dev):
        stream = torch.cuda.current_stream(dev).cuda_stream
        _checked(driver.cuLaunchKernel(kernel, blocks, 1, 1, threads, 1, 1, 0,
                                       stream, ctypes.addressof(ptrs), 0))
    return True


_CSR_ATT_2D_SRC = r"""
extern "C" __global__ void csr_att_2d(
    const float* Y, const long long* indptr, const int* indices, const float* weights,
    float* out, const int N, const float scale, const float c_tail
) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float x0 = Y[2 * i];
    const float y0 = Y[2 * i + 1];
    float fx = 0.f, fy = 0.f;
    const long long start = indptr[i];
    const long long stop = indptr[i + 1];
    for (long long p = start; p < stop; ++p) {
        const long long j = indices[p];
        const float dx = x0 - Y[2 * j];
        const float dy = y0 - Y[2 * j + 1];
        const float inv = 1.f / (1.f + dx * dx + dy * dy);
        const float c = weights[p] * (inv + c_tail * sqrtf(inv));
        fx += c * dx;
        fy += c * dy;
    }
    out[2 * i] = fx * scale;
    out[2 * i + 1] = fy * scale;
}
"""

_CSR_ATT_3D_SRC = r"""
extern "C" __global__ void csr_att_3d(
    const float* Y, const long long* indptr, const int* indices, const float* weights,
    float* out, const int N, const float scale, const float c_tail
) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float x0 = Y[3 * i];
    const float y0 = Y[3 * i + 1];
    const float z0 = Y[3 * i + 2];
    float fx = 0.f, fy = 0.f, fz = 0.f;
    const long long start = indptr[i];
    const long long stop = indptr[i + 1];
    for (long long p = start; p < stop; ++p) {
        const long long j = indices[p];
        const float dx = x0 - Y[3 * j];
        const float dy = y0 - Y[3 * j + 1];
        const float dz = z0 - Y[3 * j + 2];
        const float inv = 1.f / (1.f + dx * dx + dy * dy + dz * dz);
        const float c = weights[p] * (inv + c_tail * sqrtf(inv));
        fx += c * dx;
        fy += c * dy;
        fz += c * dz;
    }
    out[3 * i] = fx * scale;
    out[3 * i + 1] = fy * scale;
    out[3 * i + 2] = fz * scale;
}
"""

_CSR_ATT_CAUCHY_P3M_3D_SRC = r"""
extern "C" __global__ void csr_att_cauchy_p3m_3d(
    const float* Y, const long long* indptr, const int* indices, const float* weights,
    const float* h_ptr, const float* rep_scale_ptr,
    float* att_out, float* rep_inout, const int N, const float att_scale, const float c_tail
) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float h = h_ptr[0];
    const float h2 = h * h;
    const float rscale = rep_scale_ptr[0];
    const float x0 = Y[3 * i];
    const float y0 = Y[3 * i + 1];
    const float z0 = Y[3 * i + 2];
    float ax = 0.f, ay = 0.f, az = 0.f;
    float rx = 0.f, ry = 0.f, rz = 0.f;
    const long long start = indptr[i];
    const long long stop = indptr[i + 1];
    for (long long p = start; p < stop; ++p) {
        const long long j = indices[p];
        const float dx = x0 - Y[3 * j];
        const float dy = y0 - Y[3 * j + 1];
        const float dz = z0 - Y[3 * j + 2];
        const float r2 = dx * dx + dy * dy + dz * dz;
        const float inv = 1.f / (1.f + r2);
        const float ca = weights[p] * (inv + c_tail * sqrtf(inv));
        ax += ca * dx; ay += ca * dy; az += ca * dz;
        const float invh = 1.f / (1.f + h2 + r2);
        const float ksub = inv * inv - invh * invh;
        rx += ksub * dx; ry += ksub * dy; rz += ksub * dz;
    }
    att_out[3 * i] = ax * att_scale;
    att_out[3 * i + 1] = ay * att_scale;
    att_out[3 * i + 2] = az * att_scale;
    rep_inout[3 * i] += rx * rscale;
    rep_inout[3 * i + 1] += ry * rscale;
    rep_inout[3 * i + 2] += rz * rscale;
}
"""

_CIC_SCATTER_2D_SRC = r"""
extern "C" __global__ void cic_scatter_2d(
    const float* Y, const float* origin, const float* inv_h_ptr, const float* mass,
    float* rho_pad, float* m2_out, const int N, const int G, const int G2, const int has_mass, const int has_m2
) {
    const long long p = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= N) return;
    const float inv_h = inv_h_ptr[0];
    const float top = float(G) - 1.0001f;
    const float ux = (Y[2 * p] - origin[0]) * inv_h;
    const float uy = (Y[2 * p + 1] - origin[1]) * inv_h;
    if (!(ux >= 0.f && ux <= top && uy >= 0.f && uy <= top)) return;
    const int ix = int(ux);
    const int iy = int(uy);
    const float fx = ux - float(ix);
    const float fy = uy - float(iy);
    const float m = has_mass ? mass[p] : 1.f;
    const float ox = (1.f - fx) * m;
    const float mx = fx * m;
    const int row0 = ix * G2 + iy;
    const int row1 = (ix + 1) * G2 + iy;
    atomicAdd(&rho_pad[row0],     ox * (1.f - fy));
    atomicAdd(&rho_pad[row0 + 1], ox * fy);
    atomicAdd(&rho_pad[row1],     mx * (1.f - fy));
    atomicAdd(&rho_pad[row1 + 1], mx * fy);
    if (has_m2) atomicAdd(m2_out, m * m);
}
"""

_CIC_GATHER_2D_SRC = r"""
extern "C" __global__ void cic_gather_2d(
    const float* Y, const float* origin, const float* inv_h_ptr, const float* mass,
    const float* Fx, const float* Fy, const float* scale_ptr,
    float* out, const int N, const int G, const int has_mass
) {
    const long long p = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= N) return;
    const float inv_h = inv_h_ptr[0];
    const float h = 1.f / inv_h;
    const float top = float(G) - 1.0001f;
    const float ux = (Y[2 * p] - origin[0]) * inv_h;
    const float uy = (Y[2 * p + 1] - origin[1]) * inv_h;
    const float u = fmaxf(0.f, fminf(ux, top));
    const float v = fmaxf(0.f, fminf(uy, top));
    const float dux = ux - u;
    const float duy = uy - v;
    const float inv_d = 1.f / (1.f + (dux * dux + duy * duy) * (h * h));
    const float decay = inv_d * sqrtf(inv_d);
    const int ix = int(u);
    const int iy = int(v);
    const float fx = u - float(ix);
    const float fy = v - float(iy);
    const float w00 = (1.f - fx) * (1.f - fy);
    const float w01 = (1.f - fx) * fy;
    const float w10 = fx * (1.f - fy);
    const float w11 = fx * fy;
    const int r0 = ix * G + iy;
    const int r1 = (ix + 1) * G + iy;
    const float gx = w00 * Fx[r0] + w01 * Fx[r0 + 1] + w10 * Fx[r1] + w11 * Fx[r1 + 1];
    const float gy = w00 * Fy[r0] + w01 * Fy[r0 + 1] + w10 * Fy[r1] + w11 * Fy[r1 + 1];
    const float sc = scale_ptr[0] * decay * (has_mass ? mass[p] : 1.f);
    out[2 * p] = gx * sc;
    out[2 * p + 1] = gy * sc;
}
"""

_CIC_SCATTER_3D_SRC = r"""
extern "C" __global__ void cic_scatter_3d(
    const float* Y, const float* origin, const float* inv_h_ptr, const float* mass,
    float* rho_pad, float* m2_out, const int N, const int G, const int G2, const int has_mass, const int has_m2
) {
    const long long p = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= N) return;
    const float inv_h = inv_h_ptr[0];
    const float top = float(G) - 1.0001f;
    const float ux = (Y[3 * p] - origin[0]) * inv_h;
    const float uy = (Y[3 * p + 1] - origin[1]) * inv_h;
    const float uz = (Y[3 * p + 2] - origin[2]) * inv_h;
    if (!(ux >= 0.f && ux <= top && uy >= 0.f && uy <= top && uz >= 0.f && uz <= top)) return;
    const int ix = int(ux), iy = int(uy), iz = int(uz);
    const float fx = ux - float(ix), fy = uy - float(iy), fz = uz - float(iz);
    const float ox = 1.f - fx, oy = 1.f - fy, oz = 1.f - fz;
    const float m = has_mass ? mass[p] : 1.f;
    const int s0 = G2 * G2;
    const int b00 = ix * s0 + iy * G2 + iz;
    const int b01 = b00 + G2;
    const int b10 = b00 + s0;
    const int b11 = b01 + s0;
    const float w00 = m * ox * oy, w01 = m * ox * fy, w10 = m * fx * oy, w11 = m * fx * fy;
    atomicAdd(&rho_pad[b00],     w00 * oz);
    atomicAdd(&rho_pad[b00 + 1], w00 * fz);
    atomicAdd(&rho_pad[b01],     w01 * oz);
    atomicAdd(&rho_pad[b01 + 1], w01 * fz);
    atomicAdd(&rho_pad[b10],     w10 * oz);
    atomicAdd(&rho_pad[b10 + 1], w10 * fz);
    atomicAdd(&rho_pad[b11],     w11 * oz);
    atomicAdd(&rho_pad[b11 + 1], w11 * fz);
    if (has_m2) atomicAdd(m2_out, m * m);
}
"""

_CIC_GATHER_3D_SRC = r"""
extern "C" __global__ void cic_gather_3d(
    const float* Y, const float* origin, const float* inv_h_ptr, const float* mass,
    const float* Fx, const float* Fy, const float* Fz, const float* scale_ptr,
    float* out, const int N, const int G, const int has_mass
) {
    const long long p = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= N) return;
    const float inv_h = inv_h_ptr[0];
    const float h = 1.f / inv_h;
    const float top = float(G) - 1.0001f;
    const float ux = (Y[3 * p] - origin[0]) * inv_h;
    const float uy = (Y[3 * p + 1] - origin[1]) * inv_h;
    const float uz = (Y[3 * p + 2] - origin[2]) * inv_h;
    const float u = fmaxf(0.f, fminf(ux, top));
    const float v = fmaxf(0.f, fminf(uy, top));
    const float w = fmaxf(0.f, fminf(uz, top));
    const float dux = ux - u, duy = uy - v, duz = uz - w;
    const float inv_d = 1.f / (1.f + (dux * dux + duy * duy + duz * duz) * (h * h));
    const float decay = inv_d * sqrtf(inv_d);
    const int ix = int(u), iy = int(v), iz = int(w);
    const float fx = u - float(ix), fy = v - float(iy), fz = w - float(iz);
    const float ox = 1.f - fx, oy = 1.f - fy, oz = 1.f - fz;
    const float w000 = ox*oy*oz, w001 = ox*oy*fz, w010 = ox*fy*oz, w011 = ox*fy*fz;
    const float w100 = fx*oy*oz, w101 = fx*oy*fz, w110 = fx*fy*oz, w111 = fx*fy*fz;
    const int G2 = G * G;
    const int b00 = ix * G2 + iy * G + iz;
    const int b01 = b00 + G;
    const int b10 = b00 + G2;
    const int b11 = b01 + G2;
    const float gx = w000*Fx[b00] + w001*Fx[b00+1] + w010*Fx[b01] + w011*Fx[b01+1]
                   + w100*Fx[b10] + w101*Fx[b10+1] + w110*Fx[b11] + w111*Fx[b11+1];
    const float gy = w000*Fy[b00] + w001*Fy[b00+1] + w010*Fy[b01] + w011*Fy[b01+1]
                   + w100*Fy[b10] + w101*Fy[b10+1] + w110*Fy[b11] + w111*Fy[b11+1];
    const float gz = w000*Fz[b00] + w001*Fz[b00+1] + w010*Fz[b01] + w011*Fz[b01+1]
                   + w100*Fz[b10] + w101*Fz[b10+1] + w110*Fz[b11] + w111*Fz[b11+1];
    const float sc = scale_ptr[0] * decay * (has_mass ? mass[p] : 1.f);
    out[3 * p] = gx * sc;
    out[3 * p + 1] = gy * sc;
    out[3 * p + 2] = gz * sc;
}
"""

_LMC_STATS_2D_SRC = r"""
extern "C" __global__ void lmc_stats_2d(
    const float* Y, const float* Y_lm, const float* B_tgt,
    double* sums3, const int N, const int L
) {
    __shared__ double sA[256], sA2[256], sAB[256];
    const int tid = threadIdx.x;
    const long long i = (long long)blockIdx.x * blockDim.x + tid;
    double a_sum = 0.0, a2_sum = 0.0, ab_sum = 0.0;
    if (i < N) {
        const float y0 = Y[2 * i], y1 = Y[2 * i + 1];
        const float* brow = B_tgt + i * (long long)L;
        for (int m = 0; m < L; ++m) {
            const float dx = y0 - Y_lm[2 * m];
            const float dy = y1 - Y_lm[2 * m + 1];
            const float r = sqrtf(dx * dx + dy * dy + 1e-6f);
            const double a = (double)sqrtf(r + 1e-2f);
            a_sum += a; a2_sum += a * a; ab_sum += a * (double)brow[m];
        }
    }
    sA[tid] = a_sum; sA2[tid] = a2_sum; sAB[tid] = ab_sum;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            sA[tid] += sA[tid + st];
            sA2[tid] += sA2[tid + st];
            sAB[tid] += sAB[tid + st];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(&sums3[0], sA[0]);
        atomicAdd(&sums3[1], sA2[0]);
        atomicAdd(&sums3[2], sAB[0]);
    }
}
"""

_LMC_GRAD_BAL_2D_SRC = r"""
extern "C" __global__ void lmc_grad_bal_2d(
    const float* Y, const float* Y_lm, const float* B_tgt,
    const double* sums3, float* out_pt, const int N, const int L
) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const double inv_nl_d = 1.0 / ((double)N * (double)L);
    const double mu_a_d = sums3[0] * inv_nl_d;
    const double var_d = sums3[1] * inv_nl_d - mu_a_d * mu_a_d;
    const float inv_nl = (float)inv_nl_d;
    const float mu_a = (float)mu_a_d;
    const float sig_a = (float)sqrt(var_d > 1e-12 ? var_d : 1e-12);
    const float inv_sig = 1.f / sig_a;
    const float r_corr = (float)((sums3[2] * inv_nl_d) / (double)sig_a);
    const float r_inv_sig = r_corr * inv_sig;
    const float y0 = Y[2 * i], y1 = Y[2 * i + 1];
    const float* brow = B_tgt + i * L;
    float gx = 0.f, gy = 0.f;
    for (int m = 0; m < L; ++m) {
        const float dx = y0 - Y_lm[2 * m];
        const float dy = y1 - Y_lm[2 * m + 1];
        const float r = sqrtf(dx * dx + dy * dy + 1e-6f);
        const float a = sqrtf(r + 1e-2f);
        const float gA = -(brow[m] - r_inv_sig * (a - mu_a)) * inv_nl;
        const float wp = gA / (2.f * a * (r + 1e-2f));
        gx += wp * dx; gy += wp * dy;
    }
    out_pt[2 * i] = gx;
    out_pt[2 * i + 1] = gy;
}
"""

_LMC_STATS_3D_SRC = r"""
extern "C" __global__ void lmc_stats_3d(
    const float* Y, const float* Y_lm, const float* B_tgt,
    double* sums3, const int N, const int L
) {
    __shared__ double sA[256], sA2[256], sAB[256];
    const int tid = threadIdx.x;
    const long long i = (long long)blockIdx.x * blockDim.x + tid;
    double a_sum = 0.0, a2_sum = 0.0, ab_sum = 0.0;
    if (i < N) {
        const float y0 = Y[3 * i], y1 = Y[3 * i + 1], y2 = Y[3 * i + 2];
        const float* brow = B_tgt + i * (long long)L;
        for (int m = 0; m < L; ++m) {
            const float dx = y0 - Y_lm[3 * m];
            const float dy = y1 - Y_lm[3 * m + 1];
            const float dz = y2 - Y_lm[3 * m + 2];
            const float r = sqrtf(dx * dx + dy * dy + dz * dz + 1e-6f);
            const double a = (double)sqrtf(r + 1e-2f);
            a_sum += a; a2_sum += a * a; ab_sum += a * (double)brow[m];
        }
    }
    sA[tid] = a_sum; sA2[tid] = a2_sum; sAB[tid] = ab_sum;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            sA[tid] += sA[tid + st];
            sA2[tid] += sA2[tid + st];
            sAB[tid] += sAB[tid + st];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(&sums3[0], sA[0]);
        atomicAdd(&sums3[1], sA2[0]);
        atomicAdd(&sums3[2], sAB[0]);
    }
}
"""

_LMC_GRAD_BAL_3D_SRC = r"""
extern "C" __global__ void lmc_grad_bal_3d(
    const float* Y, const float* Y_lm, const float* B_tgt,
    const double* sums3, float* out_pt, const int N, const int L
) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const double inv_nl_d = 1.0 / ((double)N * (double)L);
    const double mu_a_d = sums3[0] * inv_nl_d;
    const double var_d = sums3[1] * inv_nl_d - mu_a_d * mu_a_d;
    const float inv_nl = (float)inv_nl_d;
    const float mu_a = (float)mu_a_d;
    const float sig_a = (float)sqrt(var_d > 1e-12 ? var_d : 1e-12);
    const float inv_sig = 1.f / sig_a;
    const float r_corr = (float)((sums3[2] * inv_nl_d) / (double)sig_a);
    const float r_inv_sig = r_corr * inv_sig;
    const float y0 = Y[3 * i], y1 = Y[3 * i + 1], y2 = Y[3 * i + 2];
    const float* brow = B_tgt + i * L;
    float gx = 0.f, gy = 0.f, gz = 0.f;
    for (int m = 0; m < L; ++m) {
        const float dx = y0 - Y_lm[3 * m];
        const float dy = y1 - Y_lm[3 * m + 1];
        const float dz = y2 - Y_lm[3 * m + 2];
        const float r = sqrtf(dx * dx + dy * dy + dz * dz + 1e-6f);
        const float a = sqrtf(r + 1e-2f);
        const float gA = -(brow[m] - r_inv_sig * (a - mu_a)) * inv_nl;
        const float wp = gA / (2.f * a * (r + 1e-2f));
        gx += wp * dx; gy += wp * dy; gz += wp * dz;
    }
    out_pt[3 * i] = gx;
    out_pt[3 * i + 1] = gy;
    out_pt[3 * i + 2] = gz;
}
"""

_JACOBS_STEP_SRC = r"""
extern "C" __global__ void jacobs_step(
    float* Y, float* vel, float* gains, const float* grad,
    const long long ND, const float lr, const float mom
) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ND) return;
    const float g = grad[i];
    const float v = vel[i];
    float gn = gains[i];
    gn = ((g * v) < 0.f) ? (gn + 0.2f) : fmaxf(gn * 0.8f, 0.01f);
    const float vn = mom * v - lr * gn * g;
    gains[i] = gn;
    vel[i] = vn;
    Y[i] += vn;
}
"""

class CudaAttraction:
    """Zero-atomic CSR attraction on CUDA (2D & 3D + fused 3D Cauchy P3M)."""
    def __init__(self, N: int, src: torch.Tensor, dst: torch.Tensor, w: torch.Tensor):
        dev = src.device
        order = torch.argsort(src)
        src_s = src[order]
        self.indices = dst[order].to(torch.int32).contiguous()
        self.weights = w[order].to(torch.float32).contiguous()
        counts = torch.bincount(src_s, minlength=N)
        indptr = torch.zeros(N + 1, device=dev, dtype=torch.int64)
        indptr[1:] = torch.cumsum(counts, dim=0).to(torch.int64)
        self.indptr = indptr.contiguous()
        self.N = int(N)

    def __call__(self, Y: torch.Tensor, scale: float, out: torch.Tensor, c_tail: float = 0.01) -> bool:
        d = Y.shape[1]
        if d == 2:
            return _launch_ex(_CSR_ATT_2D_SRC, b"csr_att_2d",
                              (Y, self.indptr, self.indices, self.weights, out),
                              (self.N, float(scale), float(c_tail)), (self.N + 255) // 256, 256, fast_math=True)
        if d == 3:
            return _launch_ex(_CSR_ATT_3D_SRC, b"csr_att_3d",
                              (Y, self.indptr, self.indices, self.weights, out),
                              (self.N, float(scale), float(c_tail)), (self.N + 255) // 256, 256, fast_math=True)
        return False

    def with_cauchy_p3m_3d(self, Y, att_scale, c_tail, rep_scale_t, h_t, att_out, rep_inout) -> bool:
        return _launch_ex(
            _CSR_ATT_CAUCHY_P3M_3D_SRC, b"csr_att_cauchy_p3m_3d",
            (Y, self.indptr, self.indices, self.weights, h_t, rep_scale_t, att_out, rep_inout),
            (self.N, float(att_scale), float(c_tail)), (self.N + 255) // 256, 256, fast_math=True,
        )


def cic_scatter_2d_cuda(Y, origin, inv_h_t, mass, rho_pad, G, m2_out=None):
    N = len(Y)
    has_m = 1 if mass is not None else 0
    has_m2 = 1 if m2_out is not None else 0
    m_t = mass.contiguous() if mass is not None else Y
    m2_t = m2_out if has_m2 else rho_pad
    return _launch_ex(_CIC_SCATTER_2D_SRC, b"cic_scatter_2d",
                      (Y, origin, inv_h_t, m_t, rho_pad, m2_t),
                      (N, int(G), int(2 * G), has_m, has_m2), (N + 255) // 256, 256, fast_math=True)


def cic_gather_2d_cuda(Y, origin, inv_h_t, mass, Fx, Fy, scale_t, out, G):
    N = len(Y)
    has_m = 1 if mass is not None else 0
    m_t = mass.contiguous() if mass is not None else Y
    return _launch_ex(_CIC_GATHER_2D_SRC, b"cic_gather_2d",
                      (Y, origin, inv_h_t, m_t, Fx, Fy, scale_t, out),
                      (N, int(G), has_m), (N + 255) // 256, 256, fast_math=True)


def cic_scatter_3d_cuda(Y, origin, inv_h_t, mass, rho_pad, G, m2_out=None):
    N = len(Y)
    has_m = 1 if mass is not None else 0
    has_m2 = 1 if m2_out is not None else 0
    m_t = mass.contiguous() if mass is not None else Y
    m2_t = m2_out if has_m2 else rho_pad
    return _launch_ex(_CIC_SCATTER_3D_SRC, b"cic_scatter_3d",
                      (Y, origin, inv_h_t, m_t, rho_pad, m2_t),
                      (N, int(G), int(2 * G), has_m, has_m2), (N + 255) // 256, 256, fast_math=True)


def cic_gather_3d_cuda(Y, origin, inv_h_t, mass, Fx, Fy, Fz, scale_t, out, G):
    N = len(Y)
    has_m = 1 if mass is not None else 0
    m_t = mass.contiguous() if mass is not None else Y
    return _launch_ex(_CIC_GATHER_3D_SRC, b"cic_gather_3d",
                      (Y, origin, inv_h_t, m_t, Fx, Fy, Fz, scale_t, out),
                      (N, int(G), has_m), (N + 255) // 256, 256, fast_math=True)


_SUMS3_F64_CACHE: dict[int, torch.Tensor] = {}


def lmc_grad_bal_cuda(Y, Y_lm, B_tgt, sums3, out_pt):
    N, D = Y.shape
    L = Y_lm.shape[0]
    if D not in (2, 3):
        return False
    if sums3.dtype != torch.float64:
        di = Y.device.index if Y.device.index is not None else torch.cuda.current_device()
        buf = _SUMS3_F64_CACHE.get(di)
        if buf is None:
            buf = torch.empty(3, device=Y.device, dtype=torch.float64)
            _SUMS3_F64_CACHE[di] = buf
        sums3 = buf
    sums3.zero_()
    blocks = (N + 255) // 256
    if D == 2:
        ok1 = _launch_ex(_LMC_STATS_2D_SRC, b"lmc_stats_2d",
                         (Y, Y_lm, B_tgt, sums3), (N, L), blocks, 256, fast_math=True)
        if not ok1:
            return False
        return _launch_ex(_LMC_GRAD_BAL_2D_SRC, b"lmc_grad_bal_2d",
                          (Y, Y_lm, B_tgt, sums3, out_pt), (N, L), blocks, 256, fast_math=True)
    ok1 = _launch_ex(_LMC_STATS_3D_SRC, b"lmc_stats_3d",
                     (Y, Y_lm, B_tgt, sums3), (N, L), blocks, 256, fast_math=True)
    if not ok1:
        return False
    return _launch_ex(_LMC_GRAD_BAL_3D_SRC, b"lmc_grad_bal_3d",
                      (Y, Y_lm, B_tgt, sums3, out_pt), (N, L), blocks, 256, fast_math=True)


def jacobs_step_cuda(Y, vel, gains, grad, lr: float, mom: float) -> bool:
    nd = int(Y.numel())
    return _launch_ex(_JACOBS_STEP_SRC, b"jacobs_step",
                      (Y, vel, gains, grad), (ctypes.c_longlong(nd), float(lr), float(mom)),
                      (nd + 255) // 256, 256, fast_math=True)


_BARY_SPREAD_SRC = r"""
extern "C" __global__ void bary_spread_nd(
    const float* Z, const long long* lm_idx, const float* B_vals,
    float* out, const int N, const int K, const int D,
    const float alpha_self, const float alpha_spread
) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const long long* id_row = lm_idx + i * K;
    const float* bw_row = B_vals + i * K;
    float* oi = out + i * D;
    for (int d = 0; d < D; ++d) {
        float acc = 0.f;
        for (int k = 0; k < K; ++k) {
            acc += bw_row[k] * Z[id_row[k] * D + d];
        }
        oi[d] = alpha_self * oi[d] + alpha_spread * acc;
    }
}
"""


def bary_spread_cuda(
    Z: torch.Tensor, lm_idx: torch.Tensor, B_vals: torch.Tensor, out: torch.Tensor,
    alpha_self: float = 0.0, alpha_spread: float = 1.0,
) -> bool:
    """Fused in-place out = alpha_self * out + alpha_spread * sum_k B[i, k] Z[lm_idx[i, k]]."""
    N, D = out.shape
    K = lm_idx.shape[1]
    return _launch_ex(
        _BARY_SPREAD_SRC, b"bary_spread_nd",
        (Z.contiguous(), lm_idx.contiguous(), B_vals.contiguous(), out),
        (int(N), int(K), int(D), float(alpha_self), float(alpha_spread)),
        (N + 255) // 256, 256, fast_math=True,
    )


_BARY_REDUCE_SRC = r"""
extern "C" __global__ void bary_reduce_nd(
    const float* Y, const long long* lm_idx, const float* B_vals,
    float* Z_out, const int N, const int K, const int D
) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const long long* id_row = lm_idx + i * K;
    const float* bw_row = B_vals + i * K;
    const float* yi = Y + i * D;
    for (int k = 0; k < K; ++k) {
        const float w = bw_row[k];
        float* zk = Z_out + id_row[k] * D;
        for (int d = 0; d < D; ++d) {
            atomicAdd(&zk[d], w * yi[d]);
        }
    }
}
"""


def bary_reduce_cuda(
    Y: torch.Tensor, lm_idx: torch.Tensor, B_vals: torch.Tensor, inv_mass: torch.Tensor,
    Z_out: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Fused Z = (B^T Y) / mass on CUDA without per-slot index_add_ loops."""
    N, D = Y.shape
    M = inv_mass.shape[0]
    K = lm_idx.shape[1]
    if Z_out is None:
        Z_out = torch.zeros((M, D), device=Y.device, dtype=Y.dtype)
    else:
        Z_out.zero_()
    ok = _launch_ex(
        _BARY_REDUCE_SRC, b"bary_reduce_nd",
        (Y.contiguous(), lm_idx.contiguous(), B_vals.contiguous(), Z_out),
        (int(N), int(K), int(D)),
        (N + 255) // 256, 256, fast_math=True,
    )
    if not ok:
        return None
    Z_out.mul_(inv_mass.unsqueeze(1))
    return Z_out
