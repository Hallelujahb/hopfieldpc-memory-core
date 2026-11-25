"""The retrieval and diagnostics fast paths must not change any result.

``_reference_retrieve`` is the straightforward per-step implementation (cast,
normalize, shift, scale, softmax, readout) that ``hopfield_retrieve`` used
before the redundant passes were removed. Everything here compares the
optimized code against it: values, gradients, dtypes and the amount of
per-update work.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from hopfieldpc import (
    HopfieldMemory,
    HopfieldShapeError,
    argmax_memory_index,
    attention_entropy,
    build_retrieval_diagnostics,
    functional,
    hopfield_retrieve,
    max_attention_weight,
    multi_step_retrieve,
    selected_memory_distance,
    topk_mass,
)


def _reference_retrieve(query, memory, *, beta, normalize):
    input_dtype = query.dtype
    working = (
        torch.float32 if input_dtype in (torch.float16, torch.bfloat16) else input_dtype
    )
    q, m = query.to(working), memory.to(working)
    if normalize:
        qs, ms = (
            F.normalize(q, p=2, dim=-1, eps=1e-8),
            F.normalize(m, p=2, dim=-1, eps=1e-8),
        )
    else:
        qs, ms = q, m
    sim = torch.matmul(qs, ms.transpose(0, 1))
    sim = sim - sim.amax(dim=-1, keepdim=True)
    w = torch.softmax(beta * sim, dim=-1)
    return torch.matmul(w, m).to(input_dtype), w.to(input_dtype)


def _reference_multi_step(query, memory, *, beta, num_updates, normalize):
    state, weights = query, None
    for _ in range(num_updates):
        state, weights = _reference_retrieve(
            state, memory, beta=beta, normalize=normalize
        )
    return state, weights


TOL = {torch.float64: 1e-12, torch.float32: 1e-6, torch.bfloat16: 0.0}


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32, torch.bfloat16])
@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("num_updates", [1, 2, 5])
@pytest.mark.parametrize("beta", [0.5, 10.0, 1e4])
def test_multi_step_matches_reference(dtype, normalize, num_updates, beta) -> None:
    torch.manual_seed(0)
    query = torch.randn(5, 16).to(dtype)
    memory = torch.randn(40, 16).to(dtype)

    got_r, got_w = multi_step_retrieve(
        query, memory, beta=beta, num_updates=num_updates, normalize=normalize
    )
    ref_r, ref_w = _reference_multi_step(
        query, memory, beta=beta, num_updates=num_updates, normalize=normalize
    )

    assert got_r.dtype == dtype and got_w.dtype == dtype
    tol = TOL[dtype]
    assert torch.allclose(got_r, ref_r, rtol=0, atol=tol)
    assert torch.allclose(got_w, ref_w, rtol=0, atol=tol)


@pytest.mark.parametrize("normalize", [False, True])
def test_return_states_matches_reference(normalize) -> None:
    torch.manual_seed(1)
    query, memory = torch.randn(3, 8), torch.randn(12, 8)
    _, _, states = multi_step_retrieve(
        query, memory, beta=4.0, num_updates=3, normalize=normalize, return_states=True
    )
    assert len(states) == 4 and torch.equal(states[0], query)
    for t in range(1, 4):
        ref, _ = _reference_multi_step(
            query, memory, beta=4.0, num_updates=t, normalize=normalize
        )
        assert torch.allclose(states[t], ref, atol=1e-6)


@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("num_updates", [1, 3])
def test_gradients_match_reference(normalize, num_updates) -> None:
    """Detaching the softmax shift and shifting in place must not change autograd."""

    torch.manual_seed(2)

    def grads(fn):
        q = torch.randn(4, 8, dtype=torch.float64, requires_grad=True)
        m = torch.randn(11, 8, dtype=torch.float64, requires_grad=True)
        retrieved, weights = fn(q, m)
        loss = (retrieved**2).sum() + (weights * torch.arange(11.0)).sum()
        return torch.autograd.grad(loss, (q, m)), (q.detach(), m.detach())

    torch.manual_seed(2)
    (gq, gm), _ = grads(
        lambda q, m: multi_step_retrieve(
            q, m, beta=3.0, num_updates=num_updates, normalize=normalize
        )
    )
    torch.manual_seed(2)
    (rq, rm), _ = grads(
        lambda q, m: _reference_multi_step(
            q, m, beta=3.0, num_updates=num_updates, normalize=normalize
        )
    )
    assert torch.allclose(gq, rq, rtol=0, atol=1e-10)
    assert torch.allclose(gm, rm, rtol=0, atol=1e-10)


def test_inputs_are_not_modified_in_place() -> None:
    torch.manual_seed(3)
    query, memory = torch.randn(3, 8), torch.randn(9, 8)
    q0, m0 = query.clone(), memory.clone()
    hopfield_retrieve(query, memory, beta=50.0)
    multi_step_retrieve(query, memory, beta=50.0, num_updates=3, normalize=True)
    assert torch.equal(query, q0) and torch.equal(memory, m0)


def test_extreme_beta_stays_finite() -> None:
    """The shift still runs before beta scaling, so a huge beta cannot overflow."""

    torch.manual_seed(7)
    query, memory = torch.randn(4, 8) * 50, torch.randn(20, 8)
    # beta * (positive similarity) overflows float32 unless the scores are
    # shifted to <= 0 first.
    retrieved, weights = hopfield_retrieve(query, memory, beta=1e38)
    assert torch.isfinite(retrieved).all() and torch.isfinite(weights).all()
    assert torch.allclose(weights.sum(-1), torch.ones(4))


@pytest.mark.parametrize("normalize", [False, True])
def test_multi_step_prepares_memory_once(monkeypatch, normalize) -> None:
    """Casting/normalizing the memory is per-call work, not per-update work."""

    calls = []
    real = functional._prepare_memory

    def counting(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(functional, "_prepare_memory", counting)
    multi_step_retrieve(
        torch.randn(2, 8),
        torch.randn(10, 8),
        beta=2.0,
        num_updates=6,
        normalize=normalize,
    )
    assert len(calls) == 1
    hopfield_retrieve(torch.randn(2, 8), torch.randn(10, 8), beta=2.0)
    assert len(calls) == 2


def test_multi_step_still_validates_inputs() -> None:
    with pytest.raises(ValueError):
        multi_step_retrieve(torch.randn(2, 8), torch.randn(5, 8), num_updates=0)
    with pytest.raises(ValueError):
        multi_step_retrieve(torch.randn(2, 8), torch.randn(5, 8), beta=-1.0)
    with pytest.raises(HopfieldShapeError):
        multi_step_retrieve(torch.randn(2, 8), torch.randn(5, 9), beta=1.0)


# --- diagnostics -----------------------------------------------------------


@pytest.mark.parametrize("num_memories", [1, 2, 7, 64])
@pytest.mark.parametrize("top_k", [1, 3, 100])
def test_diagnostics_match_individual_helpers(num_memories, top_k) -> None:
    torch.manual_seed(4)
    query, memory = torch.randn(5, 8), torch.randn(num_memories, 8)
    retrieved, weights = hopfield_retrieve(query, memory, beta=3.0)

    d = build_retrieval_diagnostics(
        query=query,
        memory=memory,
        retrieved=retrieved,
        weights=weights,
        beta=3.0,
        num_updates=1,
        normalize=False,
        top_k=top_k,
    )

    assert torch.equal(d["entropy"], attention_entropy(weights))
    assert torch.equal(
        d["normalized_entropy"], attention_entropy(weights, normalize=True)
    )
    assert torch.equal(d["top1_mass"], topk_mass(weights, k=1))
    assert torch.equal(d["topk_mass"], topk_mass(weights, k=top_k))
    assert torch.equal(d["max_attention_weight"], max_attention_weight(weights))
    assert torch.equal(d["argmax_memory_index"], argmax_memory_index(weights))
    assert torch.equal(
        d["selected_memory_distance"],
        selected_memory_distance(retrieved, memory, weights),
    )
    assert d["top_k"] == min(top_k, num_memories)


def test_selected_memory_distance_accepts_precomputed_indices() -> None:
    torch.manual_seed(5)
    query, memory = torch.randn(4, 8), torch.randn(9, 8)
    retrieved, weights = hopfield_retrieve(query, memory, beta=2.0)
    idx = argmax_memory_index(weights)
    assert torch.equal(
        selected_memory_distance(retrieved, memory, weights),
        selected_memory_distance(retrieved, memory, weights, top_indices=idx),
    )


@pytest.mark.parametrize("bad_k", [0, -1, True, 1.5])
def test_build_diagnostics_rejects_invalid_top_k(bad_k) -> None:
    query, memory = torch.randn(2, 4), torch.randn(5, 4)
    retrieved, weights = hopfield_retrieve(query, memory, beta=1.0)
    with pytest.raises(ValueError):
        build_retrieval_diagnostics(
            query=query,
            memory=memory,
            retrieved=retrieved,
            weights=weights,
            beta=1.0,
            num_updates=1,
            normalize=False,
            top_k=bad_k,
        )


def test_module_output_unchanged_with_and_without_diagnostics() -> None:
    torch.manual_seed(6)
    query, memory = torch.randn(4, 8), torch.randn(16, 8)
    on = HopfieldMemory(8, beta=5.0, num_updates=3, normalize=True)(query, memory)
    off = HopfieldMemory(
        8, beta=5.0, num_updates=3, normalize=True, return_diagnostics=False
    )(query, memory)
    ref, ref_w = _reference_multi_step(
        query, memory, beta=5.0, num_updates=3, normalize=True
    )
    assert torch.equal(on.retrieved, off.retrieved)
    assert torch.allclose(on.retrieved, ref, atol=1e-6)
    assert torch.allclose(on.weights, ref_w, atol=1e-6)
