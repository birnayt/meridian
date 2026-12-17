"""Numerical and lifecycle contracts for the streaming coarse/fine solver."""
import numpy as np
import pytest
import torch

from meridian import MERIDIAN
from meridian._atlas import AtlasIndex
from meridian._charts import _graph, _optimize, refine
from meridian.megascale import fit_meridian_megascale, project_atlas


def test_atlas_all_lists_matches_brute_force_and_sparse_lists_grow():
    rng = torch.Generator().manual_seed(15)
    x = torch.randn(317, 9, generator=rng)
    q = torch.randn(131, 9, generator=rng)
    centers = torch.randn(31, 9, generator=rng)
    # Empty cells, a near-empty cell and a very long list. Make the tail of
    # that list the closest answer for a query, so truncation loses the test.
    assign = torch.zeros(len(x), dtype=torch.long)
    assign[:81], assign[81] = 1, 2
    q[0] = x[-1] + 0.015
    state = {"X_ref": x, "ivf_c": centers, "ivf_a": assign}
    all_ids, values = AtlasIndex(state, 12, len(centers))(q)
    truth = torch.cdist(q.double(), x.double())
    torch.testing.assert_close(values, truth.topk(12, largest=False).values.float(),
                               rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(values, truth.gather(1, all_ids).float(),
                               rtol=1e-4, atol=1e-5)
    assert int(all_ids[0, 0]) == len(x) - 1
    sparse = AtlasIndex(state, 12, 1)
    ids, dist = sparse(q)
    assert torch.isfinite(dist).all() and (ids.sort().values.diff() > 0).all()
    assert torch.equal(sparse(q[60:61])[0], ids[60:61])
    torch.testing.assert_close(sparse(q.flip(0))[1].flip(0), dist)


def test_multiblock_routing_restores_every_interleaved_query():
    # Cell populations straddle the tile boundary. Randomly interleave the
    # rows, then query them in smaller batches to catch leaked padding.
    gen = torch.Generator().manual_seed(343)
    centers = torch.eye(4)
    assignment = torch.arange(4).repeat_interleave(torch.tensor([5, 11, 20, 50]))
    x = centers[assignment] + 0.1 * torch.rand(len(assignment), 4, generator=gen)
    source = torch.arange(4).repeat_interleave(torch.tensor([1, 64, 65, 131]))
    q = centers[source] + 0.1 * torch.rand(len(source), 4, generator=gen)
    index = AtlasIndex(dict(X_ref=x, ivf_c=centers, ivf_a=assignment), 4, 1)
    order = torch.randperm(len(q), generator=gen)
    ids, distances = index(q[order])
    assert torch.equal(assignment[ids], source[order, None].expand_as(ids))
    # The same requests broken up differently may have different padding.
    batches = [index(batch) for batch in q.split(37)]
    assert torch.equal(ids, torch.cat([v[0] for v in batches])[order])
    torch.testing.assert_close(distances, torch.cat([v[1] for v in batches])[order])


def test_frozen_stream_replay_persistence_and_raw_units(tmp_path):
    rng = np.random.default_rng(52)
    x = 1e10 + 0.35 * rng.normal(size=(613, 7))
    # Differences disappear if the uncentered input is ever cast to fp32.
    assert np.unique(x[:, 0].astype('f')).size == 1
    model = MERIDIAN(seed=19, device='cpu', n_ivf=24, n_macro=12, n_epochs=25)
    fit_meridian_megascale(model, x, atlas_size=150, chunk_size=97, n_polish_epochs=0)
    y = model.embedding_.copy()
    assert np.isfinite(y).all() and np.ptp(y) > 0
    np.testing.assert_allclose(model.transform(x), y, atol=1e-4, rtol=1e-4)
    selected = x[[60, 7, -1, 47]]
    path = tmp_path / 'map.pkl'
    model.save(path)
    frozen = MERIDIAN.load(path)
    got = frozen.transform_with_diagnostics(selected)
    np.testing.assert_allclose(got['Y'], y[[60, 7, -1, 47]], atol=1e-4, rtol=1e-4)
    for values in got.values():
        assert np.isfinite(values).all()
    np.testing.assert_array_equal(frozen.embedding_, y)
    assert frozen.transform(x[:0]).shape == (0, 2)
    with pytest.raises(ValueError):
        frozen.transform(x[:, :-1])
    bad = x.copy()
    bad[-1, -1] = np.inf
    with pytest.raises(ValueError):
        project_atlas(frozen, bad, chunk_size=121)
    np.testing.assert_array_equal(frozen.embedding_, y)
    frozen.fit(x[:120])
    assert np.isfinite(frozen.transform(selected)).all()


def test_last_partial_chart_gets_real_neighbors_without_reordering_points():
    rng = np.random.default_rng(81)
    x = rng.normal(size=(1167, 9)).astype('f')
    y = x[:, :2].copy()
    args = (13, 3, torch.device('cpu'), np.zeros(9), 1.0)
    fitted = refine(x, y, *args)
    assert np.isfinite(fitted).all()
    assert np.all(np.linalg.norm(fitted - y, axis=1) > 0)
    permutation = rng.permutation(len(x))
    reordered = refine(x[permutation], y[permutation], *args)
    np.testing.assert_allclose(reordered, fitted[permutation], atol=1e-5)


def test_full_precision_block_solves_a_nondegenerate_objective():
    gen = torch.Generator().manual_seed(17)
    x = torch.randn(2, 96, 8, generator=gen)
    y = x[:, :, :2].contiguous()
    y -= y.mean(1, keepdim=True)
    idx, weights = _graph(x, 6)
    transformed = _optimize(y, idx, weights, 4)
    assert torch.isfinite(transformed).all()
    assert torch.mean(torch.abs(transformed - y)) > 1e-3
    # The objective normalizes local support, not raw physical coordinates.
    scaled = _optimize(y * 8, idx, weights, 4)
    torch.testing.assert_close(scaled / 8, transformed, atol=2e-5, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires a CUDA device')
def test_fused_chart_matches_reference_update():
    from meridian._charts_cuda import optimize_cuda

    gen = torch.Generator().manual_seed(77)
    x = torch.randn(2, 512, 12, generator=gen).cuda()
    y = x[:, :, :2].contiguous()
    y -= y.mean(1, keepdim=True)
    idx, weights = _graph(x, 15)
    expected = _optimize(y, idx, weights, 1)
    actual = y.clone()
    if not optimize_cuda(actual, idx, weights, 1):
        pytest.skip('optional CUDA accelerator unavailable')
    assert torch.mean(torch.abs(actual - y)) > 1e-3
    assert torch.mean(torch.abs(actual - expected)) < 1e-5
    torch.testing.assert_close(actual, expected, atol=0.001, rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires a CUDA device')
def test_cuda_single_query_can_find_neighbors_outside_a_singleton_cell():
    # On the large-CUDA path the first 16 lists used to contain one row,
    # leaving a top-k request for 15 against a single candidate.
    from meridian.primitives import ivf_exact_knn

    centers = torch.arange(128, device='cuda').float()[:, None]
    x = centers[-1].repeat(80_001, 1)
    x[0] = centers[0]
    assignment = torch.full((len(x),), 127, device=x.device, dtype=torch.long)
    assignment[0] = 0
    ids, dist = ivf_exact_knn(x, centers, assignment, k=15, n_probe=16, Q=x[:1])
    torch.testing.assert_close(dist.cpu(), torch.tensor([[0.] + [127.]*14]))
    assert (ids.sort(1).values.diff() > 0).all()


def test_routing_handles_ties_and_calibrates_with_the_query_search():
    from meridian._atlas import fit_routes
    from meridian.ood import fit_ood_state, score_ood

    gen = torch.Generator().manual_seed(79)
    x = torch.randn(2400, 20, generator=gen)
    centers = x[::50]
    assignment = torch.cdist(x, centers).argmin(1)
    k = 15
    nn = torch.cdist(x, x).fill_diagonal_(torch.inf).topk(k, largest=False).indices
    links, ids, d = fit_routes(x, centers, assignment, nn, n_probe=1)
    assert not (ids == torch.arange(len(x))[:, None]).any()
    assert (ids.sort(1).values.diff() > 0).all()
    state = fit_ood_state(ids, d)
    index = AtlasIndex(dict(X_ref=x, ivf_c=centers, ivf_a=assignment, list_links=links), k, 1)
    q = torch.randn(1600, 20, generator=gen)
    _, support = score_ood(*index(q), state)
    # Ordinary queries need to look like ordinary reference rows, even
    # with an intentionally weak one-list search in many dimensions.
    assert support.mean() > .82
    far = q * 6
    _, novelty_support = score_ood(*index(far), state)
    assert novelty_support.mean() < .1
    x = torch.zeros(100, 2)
    ties = torch.cdist(x, x).fill_diagonal_(torch.inf).topk(k, largest=False).indices
    _, ids, d = fit_routes(x, x[:4], torch.zeros(len(x), dtype=torch.long), ties, 1)
    assert not (ids == torch.arange(len(x))[:, None]).any()
    assert (ids.sort(1).values.diff() > 0).all()
    assert not d.any()
    _, support = score_ood(ids, d, fit_ood_state(ids, d))
    torch.testing.assert_close(support, torch.ones_like(support))


def test_unsupported_queries_stay_at_their_island_not_at_the_map_center():
    from meridian.ood import fit_ood_state, fit_open_space, place_queries_with_diagnostics

    g = torch.Generator().manual_seed(9)
    x = torch.randn(300, 6, generator=g)
    y = 0.5 * torch.randn(300, 2, generator=g)
    y[:150] += torch.tensor([-20., 0.])
    y[150:] += torch.tensor([20., 0.])
    dd, ii = torch.cdist(x, x).fill_diagonal_(torch.inf).topk(15, largest=False)
    calibrated = fit_ood_state(ii, dd)
    patch = (torch.arange(300) >= 150).long()
    shift = fit_open_space(y, patch, 2)
    state = dict(X_ref=x, Y_ref=y, Z_ref=torch.zeros(2, 2), sigma_ref=torch.ones(len(x)), shift_ref=shift, patch_size=150.)
    q = 20 * torch.randn(32, 6, generator=g)
    d, nn = torch.cdist(q, x[:150]).topk(15, largest=False)
    result = place_queries_with_diagnostics(q, nn, d, state, calibrated, 1., 1.,
                                             return_diagnostics=True)
    # Far queries whose neighbours all sit in the left island stay compactly anchored
    # at that island (never dragged to the map center, the other island, or smeared
    # along a 1D open-space ray), while diagnostics strictly flag them as unsupported.
    out = result['Y']
    assert torch.isfinite(out).all()
    assert (out[:, 0] < -10.).all()
    assert out.std(0).max() < 1.0
    assert float(result['in_dist_support'].max()) < 0.05
    assert float(result['novelty'].min()) > 2.0


def test_choose_atlas_is_bit_deterministic():
    from meridian.megascale import _choose_atlas
    rng = np.random.default_rng(7)
    x = rng.normal(size=(8_000, 16)).astype(np.float32)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a = _choose_atlas(x, 1_500, dev, seed=42)
    b = _choose_atlas(x, 1_500, dev, seed=42)
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_block_selection_refills_concentrated_lanes_and_handles_ties(device):
    from meridian._cuda import squared_topk

    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    gen = torch.Generator(device=device).manual_seed(139)
    for h, w, k, diagonal in [(7, 1100, 32, False), (83, 83, 15, True), (3, 40, 33, False)]:
        dots = torch.randn((2, h, w), generator=gen, device=device)
        q = torch.rand((2, h), generator=gen, device=device)
        ref = torch.rand((2, w), generator=gen, device=device)
        # Every winner for the first query is in the same warp lane.
        dots[:, 0, ::32] = 50.
        dots[:, 1, :] = 0.
        ref[0] = 0.  # all tied for the second query
        if not diagonal:
            ref[:, -3:] = torch.inf
        expected = -2 * dots
        if diagonal:
            expected.add_(q[:, :, None]).add_(ref[:, None, :])
            expected.diagonal(dim1=1, dim2=2).fill_(torch.inf)
        else:
            expected.add_(ref[:, None, :]).add_(q[:, :, None])
        values, ids = squared_topk(dots, q, ref, k, diagonal=diagonal)
        assert torch.equal(values, expected.topk(k, largest=False).values)
        assert torch.equal(values, expected.gather(2, ids))
        assert (ids.sort(dim=2).values.diff(dim=2) > 0).all()
        assert torch.isfinite(values).all()


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_exponential_draws_exhaust_distinct_support_before_repetition(device):
    from meridian.primitives import _device_centers

    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    gen = torch.Generator().manual_seed(91)
    # Distances within a group are too small for the norm/dot identity.
    x = torch.ones(96, 48) + 1.e-4 * torch.randn((96, 48), generator=gen)
    x[::2].neg_()
    points = torch.cat((x, x)).to(device)
    for alpha in (.5, 2.):
        def draw():
            return _device_centers(points, 0, 133, alpha, torch.Generator().manual_seed(37))
        ids = draw()
        assert torch.equal(ids, draw())
        assert torch.equal((ids[:len(x)] % len(x)).sort().values.cpu(), torch.arange(len(x)))
        assert (ids >= 0).all() and (ids < len(points)).all()


def test_megascale_sparse_query_matches_dense_and_high_d_replay():
    from scipy import sparse
    rng = np.random.default_rng(17)
    centers = rng.normal(0.0, 4.0, size=(6, 16)).astype(np.float32)
    labels = np.repeat(np.arange(6), 120)
    X = centers[labels] + 0.35 * rng.normal(size=(len(labels), 16)).astype(np.float32)

    m2 = fit_meridian_megascale(MERIDIAN(device="cpu", seed=42), X, atlas_size=240, n_polish_epochs=4)
    out_dense = m2.transform_with_diagnostics(X[:24], compute_ift=True)
    out_sparse = m2.transform_with_diagnostics(sparse.csr_matrix(X[:24]), compute_ift=True)
    for key in ("Y", "novelty", "in_dist_support", "distortion_kl", "crowding_anisotropy", "jacobian_norm"):
        np.testing.assert_allclose(out_sparse[key], out_dense[key], rtol=1e-5, atol=1e-5)

    m10 = fit_meridian_megascale(MERIDIAN(n_components=10, device="cpu", seed=42), X, atlas_size=240, n_polish_epochs=4)
    assert m10.embedding_.shape == (len(X), 10)
    Y_rep = m10.transform(X[:120])
    span = float(np.linalg.norm(m10.embedding_.max(axis=0) - m10.embedding_.min(axis=0)))
    rel_err = np.linalg.norm(Y_rep - m10.embedding_[:120], axis=1) / max(span, 1e-6)
    assert float((rel_err > 0.05).mean()) == 0.0
