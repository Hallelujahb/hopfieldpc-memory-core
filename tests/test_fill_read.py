"""Coverage-gated fill read: keeps visible entries, completes missing ones, leaves clean data alone."""

import pytest
import torch

from hopfieldpc.functional import calibrate_coverage_gate, fill_read


def _templates(k=10, d=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(k, d, generator=g) > 0.7).float()


def _clean(m, n=200, seed=1):
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, m.shape[0], (n,), generator=g)
    return (m[idx] + 0.05 * torch.rand(n, m.shape[1], generator=g)).clamp(0, 1), idx


def test_fill_recovers_missing_and_keeps_visible():
    m = _templates()
    clean, _ = _clean(m)
    g = torch.Generator().manual_seed(2)
    q = clean.masked_fill(torch.rand(clean.shape, generator=g) < 0.4, 0.0)   # drop 40% of entries
    center, scale = calibrate_coverage_gate(clean, m, beta=20.0)
    out, _ = fill_read(q, m, beta=20.0, gate_center=center, gate_scale=scale)
    assert (out - clean).pow(2).mean() < (q - clean).pow(2).mean()          # missing parts recovered
    visible = (clean > 0.5) & (q == clean)
    assert (out - clean).abs()[visible].mean() < 0.1                          # visible parts preserved


def test_clean_input_is_almost_untouched():
    m = _templates()
    clean, _ = _clean(m)
    center, scale = calibrate_coverage_gate(clean, m, beta=20.0)
    out, _ = fill_read(clean, m, beta=20.0, gate_center=center, gate_scale=scale)
    assert (out - clean).pow(2).mean() < 0.01


def test_gate_none_is_plain_fill_and_shapes():
    m = _templates()
    q, _ = _clean(m, n=5)
    out, w = fill_read(q, m)
    assert out.shape == q.shape and w.shape == (5, m.shape[0])
    assert torch.allclose(w.sum(-1), torch.ones(5), atol=1e-5)


def test_validation_errors():
    m = _templates()
    q = torch.rand(4, 64)
    with pytest.raises(ValueError):
        fill_read(q, m[:, :32])
    with pytest.raises(ValueError):
        fill_read(q, m, temperature=0.0)
    with pytest.raises(ValueError):
        fill_read(q, m, gate_center=0.5, gate_scale=0.0)
