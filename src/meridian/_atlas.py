"""Batch atlas queries over blocks of rows with the same inverted lists.

Lists are approximate; distances within them are not quantized. The plan is
independent of the query batch and never discards a point to pad a block.
"""
from __future__ import annotations

import torch

from ._cuda import squared_topk
from .primitives import far_norm_threshold


class AtlasIndex:
    """Reuse an immutable candidate plan for one atlas on one device."""

    def __init__(self, state, k, n_probe):
        self.x = state["X_ref"]
        self.centers = state["ivf_c"]
        self.norms = self.centers.square().sum(1)
        self.assignment = state["ivf_a"]
        self.k = k
        self.n_probe = min(n_probe, len(self.centers))
        if not 0 < k <= len(self.x) or self.n_probe < 1:
            raise ValueError("Expected positive k and n_probe, with k <= atlas size")
        counts = torch.bincount(self.assignment, minlength=len(self.centers))
        ends = counts.cumsum(0)
        order = self.assignment.argsort(stable=True)
        self.x2 = self.x.square().sum(1)
        # Sorted center lists make it possible to *grow* a sparse cell until
        # it contains enough candidates, even with many duplicate references.
        scores = torch.addmm(self.norms, self.centers, self.centers.T, alpha=-2)
        probes = scores.argsort(dim=1, stable=True)
        links = state.get("list_links")
        if links is not None:
            # Rank cells by observed flow from this cell in the fitted graph.
            # Break ties by metric distance, also covering empty source cells.
            by_count = links.gather(1, probes).argsort(dim=1, descending=True, stable=True)
            probes = probes.gather(1, by_count)
            mass = links.gather(1, probes)
            goal = mass.sum(1)
            needed = (mass.cumsum(1) < goal[:, None]).sum(1).clamp_max_(self.n_probe - 1)
            target = torch.where(counts == 0, self.n_probe - 1, needed)
        else:
            target = torch.full_like(counts, self.n_probe - 1)
        lengths = counts[probes].cumsum(1)
        target = torch.maximum(target, (lengths < k).sum(1))
        self.available = lengths.gather(1, target[:, None]).flatten()
        self.order, self.probes, self.lengths, self.ends = order, probes, lengths, ends
        # Round up only within each bucket, never pad to the largest list.
        self.width = 1 << self.available.float().log2().ceil().long()
        self.widths = torch.unique(self.width).tolist()
        # Optionally retain candidate IDs and norms, never features. Budget
        # the whole table (int64 + float32) as one distance scratch block.
        # Pathological shared lists (e.g. all duplicates) stay on demand.
        self.tables = {}
        if 3 * int(self.width.sum()) <= (1 << 26):
            self.offsets = torch.empty_like(self.width)
            for width in self.widths:
                groups = (self.width == width).nonzero().flatten()
                self.tables[width] = self._candidates(groups, width)
                self.offsets[groups] = torch.arange(len(groups), device=groups.device)

    def _candidates(self, cells, width):
        """Gather *only ids*, bounded by the distance-block scratch size."""
        rel = torch.arange(width, device=cells.device).expand(len(cells), -1).contiguous()
        stop = self.lengths[cells]
        column = torch.searchsorted(stop, rel, right=True).clamp_max_(stop.shape[1] - 1)
        center = self.probes[cells].gather(1, column)
        pos = rel - stop.gather(1, column) + self.ends[center]
        idx = self.order[pos.clamp_max_(len(self.x) - 1)]
        norms = self.x2[idx].masked_fill_(rel >= self.available[cells, None], torch.inf)
        return idx, norms

    def _call_far_float64(self, q_far, q_len_far, out_dtype):
        """Overflow-safe float64 candidate search for far OOD queries."""
        dev = q_far.device
        k = self.k
        f_max = float(torch.finfo(out_dtype).max)
        q64 = q_far.double()
        c64 = self.centers.double()
        c_norms64 = (c64 * c64).sum(1)
        cell = ((c_norms64.unsqueeze(0) - 2.0 * (q64 @ c64.T)) / q_len_far[:, None]).argmin(1)
        out_idx = torch.empty((len(q_far), k), device=dev, dtype=torch.long)
        out_dist = torch.empty((len(q_far), k), device=dev, dtype=out_dtype)
        for c_id in torch.unique(cell).tolist():
            rows = torch.nonzero(cell == c_id, as_tuple=False).squeeze(1)
            c_t = torch.tensor([c_id], device=dev, dtype=torch.long)
            avail = int(self.available[c_id].item())
            assert avail >= k
            w = int(self.width[c_id].item())
            idx_c, _ = self._candidates(c_t, w)
            cand_ids = idx_c[0, :avail]
            n_cand = len(cand_ids)
            ref64 = self.x.index_select(0, cand_ids).double()
            ref_n64 = (ref64 * ref64).sum(1)
            r_step = max(1, (1 << 20) // max(n_cand, k * q_far.shape[1], 1))
            for a in range(0, len(rows), r_step):
                rb = rows[a:a + r_step]
                qf = q64[rb]
                scores = (ref_n64.unsqueeze(0) - 2.0 * (qf @ ref64.T)) / q_len_far[rb, None]
                _, sel = torch.topk(scores, k=k, dim=1, largest=False)
                win = cand_ids[sel]
                d64 = torch.linalg.vector_norm(qf.unsqueeze(1) - self.x[win].double(), dim=-1)
                out_idx[rb] = win
                out_dist[rb] = d64.clamp_max(f_max).to(out_dtype)
        return out_idx, out_dist

    def __call__(self, q):
        dev = q.device
        k = self.k
        if len(q) > 0:
            far_thresh = far_norm_threshold(q.dtype)
            far_bool = ~(torch.linalg.vector_norm(q, dim=1) <= far_thresh)
            if bool(far_bool.any().item()):
                near_ids = torch.nonzero(~far_bool, as_tuple=False).squeeze(1)
                far_ids = torch.nonzero(far_bool, as_tuple=False).squeeze(1)
                if near_ids.numel() > 0:
                    idx_n, dist_n = self(q[near_ids])
                    out_dtype = dist_n.dtype
                else:
                    idx_n = dist_n = None
                    out_dtype = self.x2.dtype
                out_all = torch.empty((len(q), k), device=dev, dtype=torch.long)
                dist_all = torch.empty((len(q), k), device=dev, dtype=out_dtype)
                if near_ids.numel() > 0:
                    out_all[near_ids] = idx_n
                    dist_all[near_ids] = dist_n
                qf = q[far_ids]
                q_len_far = torch.linalg.vector_norm(qf.double(), dim=1)
                idx_f, dist_f = self._call_far_float64(qf, q_len_far, out_dtype)
                out_all[far_ids] = idx_f
                dist_all[far_ids] = dist_f
                return out_all, dist_all
        # The additive query norm cancels for this ranking.
        cell = torch.addmm(self.norms, q, self.centers.T, alpha=-2).argmin(1)
        order = cell.argsort(stable=True)
        count = torch.bincount(cell, minlength=len(self.centers))
        end = count.cumsum(0)
        block = 64
        num = (count + block - 1) // block
        cells = torch.repeat_interleave(num)
        first = num.cumsum(0) - num
        offset = (torch.arange(len(cells), device=dev) - first[cells]) * block
        rows = (end[cells] - count[cells] + offset)[:, None] + torch.arange(block, device=dev)
        users = order[rows.clamp_max_(len(q) - 1)]
        # Real rows keep their sorted rank plus padding from preceding cells.
        # Gather them once at the end, not once per distance block. Padding
        # may read repeated rows; none can contribute to the returned result.
        pos = torch.empty_like(order)
        padding = block * first - (end - count)
        pos[order] = torch.arange(len(q), device=dev) + padding[cell[order]]
        out = torch.empty((len(cells), block, k), device=dev, dtype=torch.long)
        dist = torch.empty_like(out, dtype=torch.float32)
        for width in self.widths:
            tiles = (self.width[cells] == width).nonzero().flatten()
            # Limit both feature storage and the distance matrix. Duplicate
            # query blocks against one cell share the candidate-id lookup.
            per_step = max(1, (1 << 26) // width // max(block, q.shape[1]))
            for part in tiles.split(per_step):
                if not len(part):
                    continue
                if self.tables:
                    group = self.offsets[cells[part]]
                    idx, norms = (t.index_select(0, group) for t in self.tables[width])
                else:
                    group, inverse = torch.unique_consecutive(cells[part], return_inverse=True)
                    idx, norms = self._candidates(group, width)
                    idx, norms = idx[inverse], norms[inverse]
                z = q[users[part]]
                ref = self.x.index_select(0, idx.flatten()).view(len(idx), width, -1)
                dots = torch.bmm(z, ref.transpose(1, 2))
                del ref
                values, nn = squared_topk(dots, z.square().sum(2), norms, k)
                nearest = idx.gather(1, nn.flatten(1)).view_as(nn)
                out.index_copy_(0, part, nearest)
                dist.index_copy_(0, part, values)
                del dots
        distances = dist.view(-1, k)[pos].clamp_min_(0).sqrt_()
        return out.view(-1, k)[pos], distances


def fit_routes(x, centers, assignment, neighbors, n_probe):
    """Learn query routing from the fitted reference graph, then calibrate it.

    Count how many directed neighbor edges join each pair of coarse cells.
    For each source, keep destinations in descending count order, stopping
    when all observed contacts are covered or n_probe cells were used.
    Leave one out with this same search; the exact fitted graph can be far
    more precise than a streaming query on a high-dimensional background.
    """
    n, k = neighbors.shape
    m = len(centers)
    pairs = assignment[:, None] * m + assignment[neighbors]
    links = torch.bincount(pairs.flatten(), minlength=m*m).view(m, m).int()
    state = dict(X_ref=x, ivf_c=centers, ivf_a=assignment, list_links=links)
    plan = AtlasIndex(state, k + 1, n_probe)
    ids, dist = plan(x)
    keep = ids != torch.arange(n, device=x.device)[:, None]
    # A tie at zero can put self outside the first k+1 candidates.
    keep[:, -1] &= ~keep.all(1)
    return links, ids[keep].view(n, k), dist[keep].view(n, k)
