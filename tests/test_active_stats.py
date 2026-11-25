import pytest
import torch

from hopfieldpc.api import GlobalDynamicConfig
from hopfieldpc.functional import masked_global_responsibilities
from hopfieldpc.global_dynamic import GlobalDynamicHopfieldBank
from hopfieldpc.sparse_pairs import active_global_responsibilities

TOL = dict(atol=1e-4, rtol=1e-3)


def make_bank(n, k, d=8, seed=0, chunk=16):
    cfg = GlobalDynamicConfig(
        dim=d, max_memories=n, initial_memories=3, min_active_memories=1, stat_chunk_size=chunk
    )
    bank = GlobalDynamicHopfieldBank(cfg)
    bank.center.zero_()
    bank.center_initialized = True
    g = torch.Generator().manual_seed(seed)
    for s in torch.randperm(n, generator=g)[:k].tolist():
        bank._activate_slot(s, torch.randn(d, generator=g))
    bank.initialized = True
    return bank, g


def old_accumulate(bank, features):
    """Verbatim copy of the pre-change implementation."""
    n_slots, d = bank.max_memories, bank.dim
    device, dtype = bank.values.device, bank.values.dtype
    n_mass = torch.zeros(n_slots, dtype=torch.float64, device=device)
    s_mass = torch.zeros(n_slots, dtype=torch.float64, device=device)
    sum_rz = torch.zeros(n_slots, d, dtype=torch.float64, device=device)
    sum_rzz = torch.zeros(n_slots, d, d, dtype=torch.float64, device=device)
    sum_rd = torch.zeros(n_slots, dtype=torch.float64, device=device)
    sum_rd2 = torch.zeros(n_slots, dtype=torch.float64, device=device)
    active = bank.mask
    chunk = bank.cfg.stat_chunk_size
    for start in range(0, features.shape[0], chunk):
        zb = features[start : start + chunk].detach().to(device=device, dtype=dtype)
        rb, sim = bank.compute_responsibilities(zb)
        rb64, zb64, sim64 = rb.to(torch.float64), zb.to(torch.float64), sim.to(torch.float64)
        n_mass += rb64.sum(dim=0)
        s_mass += rb64.pow(2).sum(dim=0)
        sum_rz += rb64.T @ zb64
        act_idx = active.nonzero().flatten()
        if act_idx.numel() > 0:
            sum_rzz[act_idx] += torch.einsum("bi,bj,bk->ijk", rb64[:, act_idx], zb64, zb64)
        dist = (1.0 - sim64).clamp(0.0, 2.0)
        sum_rd += (rb64 * dist).sum(dim=0)
        sum_rd2 += (rb64 * dist.pow(2)).sum(dim=0)
    denom = n_mass.clamp_min(bank.cfg.eps_stab)
    mu_d = sum_rd / denom
    var_d = (sum_rd2 / denom - mu_d.pow(2)).clamp_min(0.0)
    dispersion = torch.sqrt(var_d + bank.cfg.eps_stab).to(dtype)
    dispersion = torch.where(
        active & (n_mass > bank.cfg.eps_stab), dispersion, torch.zeros_like(dispersion)
    )
    return {
        "n_mass": n_mass.to(dtype), "s_mass": s_mass.to(dtype), "n_mass64": n_mass,
        "sum_rz64": sum_rz, "sum_rzz64": sum_rzz, "dispersion": dispersion,
    }


@pytest.mark.parametrize("n,k", [(40, 10), (200, 12), (64, 64)])
def test_compact_matches_dense_functional(n, k):
    g = torch.Generator().manual_seed(n + k)
    values = torch.randn(n, 8, generator=g)
    mask = torch.zeros(n, dtype=torch.bool)
    mask[torch.randperm(n, generator=g)[:k]] = True
    center = 0.1 * torch.randn(8, generator=g)
    q = torch.randn(30, 8, generator=g)
    r_d, s_d = masked_global_responsibilities(q, values, center, mask, beta_write=5.0)
    idx, r, s = active_global_responsibilities(q, values, center, mask, beta_write=5.0)
    assert torch.equal(idx, mask.nonzero().flatten())
    assert torch.allclose(r, r_d[:, idx], atol=1e-6)
    assert torch.allclose(s, s_d[:, idx], atol=1e-6)
    assert float(r_d[:, ~mask].abs().sum()) == 0.0


def test_compact_rejects_empty_mask():
    with pytest.raises(ValueError):
        active_global_responsibilities(
            torch.randn(2, 4), torch.randn(5, 4), torch.zeros(4), torch.zeros(5, dtype=torch.bool)
        )


def test_bank_compact_matches_dense():
    bank, g = make_bank(40, 10)
    z = torch.randn(25, 8, generator=g)
    r_d, s_d = bank.compute_responsibilities(z)
    idx, r, s = bank.compute_responsibilities_compact(z)
    assert torch.allclose(r, r_d[:, idx], atol=1e-6)
    assert torch.allclose(s, s_d[:, idx], atol=1e-6)


@pytest.mark.parametrize("n,k,chunk", [(40, 10, 16), (200, 12, 2048), (30, 30, 7)])
def test_accumulate_matches_old_implementation(n, k, chunk):
    bank, g = make_bank(n, k, chunk=chunk)
    feats = torch.randn(50, 8, generator=g)
    new = bank._accumulate_epoch_statistics(feats)
    old = old_accumulate(bank, feats)
    assert set(new) == set(old) | {"row_of"}
    act = bank.mask.nonzero().flatten()
    assert torch.equal(new["row_of"][act], torch.arange(act.numel()))
    assert bool((new["row_of"][~bank.mask] == -1).all())
    assert new["sum_rzz64"].shape == (act.numel(), bank.dim, bank.dim)
    assert torch.allclose(new["sum_rzz64"], old["sum_rzz64"][act], **TOL)
    for key in old:
        if key in ("sum_rzz64", "row_of"):
            continue
        assert new[key].shape == old[key].shape and new[key].dtype == old[key].dtype, key
        assert torch.allclose(new[key], old[key], **TOL), key
