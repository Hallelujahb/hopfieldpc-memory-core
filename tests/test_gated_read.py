"""Novelty-gated read and separate key/value scoring (defaults must not change anything)."""

import pytest
import torch

from hopfieldpc.functional import (
    calibrate_novelty_gate,
    hopfield_retrieve,
    multi_step_retrieve,
)


def _bank(seed: int = 0, k: int = 12, d: int = 16) -> torch.Tensor:
    return torch.randn(k, d, generator=torch.Generator().manual_seed(seed))


def test_defaults_unchanged():
    m = _bank()
    q = torch.randn(5, 16, generator=torch.Generator().manual_seed(1))
    a, wa = multi_step_retrieve(q, m, beta=4.0, normalize=True)
    b, wb = hopfield_retrieve(q, m, beta=4.0, normalize=True)
    assert torch.equal(a, b) and torch.equal(wa, wb)


def test_gate_leaves_clean_queries_and_repairs_far_queries():
    m = _bank()
    clean = m[:6] + 0.05 * torch.randn(6, 16, generator=torch.Generator().manual_seed(2))
    center, scale = calibrate_novelty_gate(clean, m, beta=8.0, normalize=True)
    out, _ = multi_step_retrieve(clean, m, beta=8.0, normalize=True, gate_center=center, gate_scale=scale)
    plain, _ = multi_step_retrieve(clean, m, beta=8.0, normalize=True)
    moved_gated = (out - clean).norm(dim=-1).mean()
    moved_plain = (plain - clean).norm(dim=-1).mean()
    assert moved_gated <= moved_plain + 1e-6

    far = m[:6] + 3.0 * torch.randn(6, 16, generator=torch.Generator().manual_seed(3))
    far_out, _ = multi_step_retrieve(far, m, beta=8.0, normalize=True, gate_center=center, gate_scale=scale)
    far_plain, _ = multi_step_retrieve(far, m, beta=8.0, normalize=True)
    # a very novel query is (almost) fully replaced by the retrieved vector
    assert (far_out - far_plain).norm(dim=-1).mean() < 0.5 * (far_plain - far).norm(dim=-1).mean()


def test_keys_change_scoring_not_values():
    m = _bank()
    q = torch.randn(4, 16, generator=torch.Generator().manual_seed(4))
    keys_m = torch.randn(12, 32, generator=torch.Generator().manual_seed(5))
    keys_q = keys_m[[3, 3, 5, 5]]                       # exact key match for memories 3 and 5
    out, w = hopfield_retrieve(q, m, beta=50.0, normalize=True, key_query=keys_q, key_memory=keys_m)
    assert w.argmax(dim=-1).tolist() == [3, 3, 5, 5]
    assert torch.allclose(out, w @ m, atol=1e-5)         # values still come from `memory`


def test_validation_errors():
    m = _bank()
    q = torch.randn(4, 16)
    with pytest.raises(ValueError):
        hopfield_retrieve(q, m, key_query=torch.randn(4, 32))             # keys must come in pairs
    with pytest.raises(ValueError):
        hopfield_retrieve(q, m, key_query=torch.randn(3, 32), key_memory=torch.randn(12, 32))
    with pytest.raises(ValueError):
        multi_step_retrieve(q, m, gate_center=1.0, gate_scale=0.0)
