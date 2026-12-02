"""Robust local ridge read: reproduces inputs near the memory span, recovers erased entries, resists outliers."""

import pytest
import torch

from hopfieldpc.functional import robust_ridge_read


def _bank(n=300, d=64, rank=5, seed=0):
    """Memories that are mixtures of a few base patterns, so a local affine fit can explain new mixtures."""
    g = torch.Generator().manual_seed(seed)
    base = torch.rand(rank, d, generator=g)
    mix = torch.rand(n, rank, generator=g)
    return (mix / mix.sum(1, keepdim=True)) @ base, base


def _queries(base, n=100, seed=1):
    g = torch.Generator().manual_seed(seed)
    mix = torch.rand(n, base.shape[0], generator=g)
    return (mix / mix.sum(1, keepdim=True)) @ base


def test_input_near_the_span_is_reproduced_not_blended():
    memory, base = _bank()
    clean = _queries(base)
    out, _ = robust_ridge_read(clean, memory, k=40, ridge=1e-3)
    assert (out - clean).pow(2).mean() < 1e-3
    # a blend of the nearest memories would be much further from the query
    plain = torch.softmax(20.0 * torch.nn.functional.normalize(clean, dim=-1) @ torch.nn.functional.normalize(memory, dim=-1).T, -1) @ memory
    assert (out - clean).pow(2).mean() < 0.2 * (plain - clean).pow(2).mean()


def test_erased_entries_are_recovered_and_visible_entries_kept_close():
    memory, base = _bank()
    clean = _queries(base)
    g = torch.Generator().manual_seed(3)
    erased = torch.rand(clean.shape, generator=g) < 0.3
    q = clean.masked_fill(erased, 0.0)
    out, _ = robust_ridge_read(q, memory, k=40, ridge=1e-3)
    assert (out - clean).pow(2).mean() < 0.3 * (q - clean).pow(2).mean()
    assert (out - clean).abs()[~erased].mean() < 0.1


def test_isolated_bright_outliers_are_suppressed():
    memory, base = _bank()
    clean = _queries(base)
    g = torch.Generator().manual_seed(4)
    spikes = torch.rand(clean.shape, generator=g) < 0.05
    q = torch.where(spikes, torch.ones_like(clean), clean)
    out, _ = robust_ridge_read(q, memory, k=40, ridge=1e-3)
    assert (out - clean).pow(2).mean() < 0.5 * (q - clean).pow(2).mean()


def test_passes_help_when_entries_are_corrupted():
    memory, base = _bank()
    clean = _queries(base)
    g = torch.Generator().manual_seed(5)
    q = clean.masked_fill(torch.rand(clean.shape, generator=g) < 0.3, 0.0)
    plain_fit, _ = robust_ridge_read(q, memory, k=40, ridge=1e-3, num_passes=0)
    robust, _ = robust_ridge_read(q, memory, k=40, ridge=1e-3, num_passes=3)
    assert (robust - clean).pow(2).mean() < (plain_fit - clean).pow(2).mean()


def test_shapes_dtype_and_chunking_do_not_change_the_result():
    memory, base = _bank()
    q = _queries(base, n=23)
    a, idx = robust_ridge_read(q, memory, k=20, batch_size=7)
    b, _ = robust_ridge_read(q, memory, k=20, batch_size=1000)
    assert a.shape == q.shape and idx.shape == (23, 20)
    assert torch.allclose(a, b, atol=1e-5)
    out64, _ = robust_ridge_read(q.double(), memory.double(), k=20)
    assert out64.dtype == torch.float64


def test_clip_is_applied_by_default_and_can_be_disabled():
    memory, base = _bank()
    memory, q = 3.0 * memory, 3.0 * _queries(base, n=20)
    clipped, _ = robust_ridge_read(q, memory, k=30, ridge=1e-3)
    free, _ = robust_ridge_read(q, memory, k=30, ridge=1e-3, clip=None)
    assert clipped.max() <= 1.0 + 1e-6
    assert free.max() > 1.0


def test_empty_batch_and_k_larger_than_memory():
    memory, base = _bank(n=10)
    out, idx = robust_ridge_read(torch.zeros(0, 64), memory)
    assert out.shape == (0, 64) and idx.shape[0] == 0
    out, idx = robust_ridge_read(_queries(base, n=3), memory, k=48)
    assert idx.shape == (3, 10)


@pytest.mark.parametrize(
    "kwargs",
    [dict(ridge=0.0), dict(scale_above=0.0), dict(scale_below=-1.0), dict(num_passes=-1), dict(batch_size=0), dict(k=1)],
)
def test_invalid_arguments_raise(kwargs):
    memory, base = _bank(n=20)
    with pytest.raises(ValueError):
        robust_ridge_read(_queries(base, n=2), memory, **kwargs)


def test_bad_shapes_raise():
    with pytest.raises(ValueError):
        robust_ridge_read(torch.zeros(3, 8), torch.zeros(5, 7))
    with pytest.raises(ValueError):
        robust_ridge_read(torch.zeros(8), torch.zeros(5, 8))
