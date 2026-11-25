import pytest
import torch

from hopfieldpc.functional import masked_gram_matrix
from hopfieldpc.sparse_pairs import SparsePairCounter, active_gram_matrix, advance_and_rank

TAU, PATIENCE, EPOCHS, MIN_ACTIVE = 0.9, 2, 4, 2


def make_bank(n, k, d=16, seed=0, dup_pairs=4):
    g = torch.Generator().manual_seed(seed)
    values = torch.randn(n, d, generator=g)
    mask = torch.zeros(n, dtype=torch.bool)
    mask[torch.randperm(n, generator=g)[:k]] = True
    act = mask.nonzero().flatten()
    for i in range(0, 2 * min(dup_pairs, k // 2), 2):
        values[act[i + 1]] = values[act[i]] + 0.01 * torch.randn(d, generator=g)
    return values, mask, values[act].mean(0)


def merge(values, mask, j, k):
    values[j] = 0.5 * (values[j] + values[k])
    mask[k] = False


def dense_reference(values, mask, center):
    """Old algorithm: dense gram, dense persistence, argmax, gram rebuilt after each merge."""
    n = values.shape[0]
    values, mask = values.clone(), mask.clone()
    pers = torch.zeros(n, n, dtype=torch.long)
    up = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
    log = []
    for e in range(EPOCHS):
        _, gram = masked_gram_matrix(values, center, mask)
        if int(mask.sum()) <= MIN_ACTIVE:
            continue
        cand = (gram > TAU) & (mask[:, None] & mask[None, :]) & up
        pers = torch.where(cand, pers + 1, torch.zeros_like(pers))
        while int(mask.sum()) > MIN_ACTIVE:
            ready = (pers >= PATIENCE) & (gram > TAU) & (mask[:, None] & mask[None, :]) & up
            if not ready.any():
                break
            flat = int(gram.masked_fill(~ready, float("-inf")).argmax())
            j, k = flat // n, flat % n
            merge(values, mask, j, k)
            pers[j, :] = 0
            pers[:, j] = 0
            pers[k, :] = 0
            pers[:, k] = 0
            log.append((e, j, k))
            _, gram = masked_gram_matrix(values, center, mask)
    return log, values, mask


def sparse_version(values, mask, center):
    n = values.shape[0]
    values, mask = values.clone(), mask.clone()
    counter = SparsePairCounter()
    log = []
    for e in range(EPOCHS):
        idx, gram = active_gram_matrix(values, center, mask)
        if int(mask.sum()) <= MIN_ACTIVE:
            continue
        ranked, _ = advance_and_rank(idx, gram, TAU, counter, PATIENCE, n)
        touched = set()
        for j, k in ranked:
            if int(mask.sum()) <= MIN_ACTIVE:
                break
            if j in touched or k in touched:
                continue
            merge(values, mask, j, k)
            counter.drop(j)
            counter.drop(k)
            touched.update((j, k))
            log.append((e, j, k))
    return log, values, mask


@pytest.mark.parametrize("n,k", [(64, 20), (200, 12), (500, 40), (300, 300)])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_merge_sequence_matches_dense_reference(n, k, seed):
    values, mask, center = make_bank(n, k, seed=seed)
    ref_log, ref_vals, ref_mask = dense_reference(values, mask, center)
    new_log, new_vals, new_mask = sparse_version(values, mask, center)
    assert ref_log, "test is vacuous: reference performed no merges"
    assert new_log == ref_log
    assert torch.equal(new_mask, ref_mask)
    assert torch.allclose(new_vals, ref_vals, atol=1e-6)


@pytest.mark.parametrize("n,k", [(64, 12), (400, 30)])
def test_active_gram_matches_masked_gram(n, k):
    values, mask, center = make_bank(n, k)
    idx, small = active_gram_matrix(values, center, mask)
    _, full = masked_gram_matrix(values, center, mask)
    assert torch.allclose(small, full[idx][:, idx], atol=1e-6)


def test_empty_mask_gives_empty_gram():
    values = torch.randn(8, 4)
    idx, gram = active_gram_matrix(values, torch.zeros(4), torch.zeros(8, dtype=torch.bool))
    assert idx.numel() == 0 and gram.shape == (0, 0)


def test_counter_caps_resets_and_drops():
    c = SparsePairCounter()
    for _ in range(5):
        c.advance([(1, 2), (3, 4)], cap=3)
    assert c.get((1, 2)) == 3 and c.get((3, 4)) == 3
    c.advance([(1, 2)], cap=3)
    assert c.get((3, 4)) == 0 and len(c) == 1
    c[1, :] = 0
    assert len(c) == 0
    c.advance([(1, 2), (2, 5)], cap=3)
    c[:, 2] = 0
    assert len(c) == 0


def test_counter_state_roundtrip_and_legacy_dense():
    c = SparsePairCounter()
    c.advance([(0, 3), (2, 7)], cap=4)
    d = SparsePairCounter()
    d.load_state(c.state())
    assert d.get((0, 3)) == 1 and d.get((2, 7)) == 1
    dense = torch.zeros(10, 10, dtype=torch.long)
    dense[0, 3] = 2
    dense[2, 7] = 5
    e = SparsePairCounter()
    e.load_dense(dense)
    assert e.get((0, 3)) == 2 and e.get((2, 7)) == 5 and len(e) == 2


def test_counter_sum_matches_dense_semantics():
    c = SparsePairCounter()
    assert int(c.sum().item()) == 0
    c.advance([(1, 2), (3, 4)], cap=5)
    c.advance([(1, 2), (3, 4)], cap=5)
    assert int(c.sum().item()) == 4
    c.zero_()
    assert int(c.sum().item()) == 0
