"""Active-slot Gram and sparse pair persistence for redundancy coalescence.

The dense version builds an N x N Gram and an N x N int64 persistence buffer
over every slot, active or not. These helpers work on the active slots only
and store persistence for the pairs that are currently above the threshold.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .functional import validate_beta, validate_normalization_epsilon


@torch.no_grad()
def active_gram_matrix(values, center, mask, *, normalization_epsilon=1e-8):
    """Return (idx, gram): active slot ids [k] and their Gram matrix [k, k]."""
    idx = mask.bool().nonzero().flatten()
    keys = F.normalize(values[idx] - center, dim=-1, eps=normalization_epsilon)
    return idx, keys @ keys.T


class SparsePairCounter:
    """Consecutive-epoch counts for slot pairs (j < k), capped at the patience.

    Capping is exact for the readiness test `count >= patience`.
    Pairs absent from the table have count 0.
    """

    def __init__(self) -> None:
        self._c: dict[tuple[int, int], int] = {}

    def __len__(self) -> int:
        return len(self._c)

    def get(self, pair) -> int:
        return self._c.get(pair, 0)

    def advance(self, pairs, cap: int) -> None:
        """Pairs in `pairs` get +1 (capped); every other pair resets to 0."""
        old = self._c
        self._c = {p: min(old.get(p, 0) + 1, cap) for p in pairs}

    def drop(self, slot: int) -> None:
        """Zero every pair that touches `slot`."""
        self._c = {p: c for p, c in self._c.items() if slot not in p}

    def zero_(self):
        self._c.clear()
        return self

    def __setitem__(self, key, value) -> None:
        # Supports the dense-style zeroing: c[j, :] = 0 and c[:, j] = 0.
        if not (isinstance(key, tuple) and len(key) == 2 and value == 0):
            raise TypeError("SparsePairCounter only supports c[j, :] = 0 and c[:, j] = 0.")
        a, b = key
        if isinstance(a, slice) and not isinstance(b, slice):
            self.drop(int(b))
        elif isinstance(b, slice) and not isinstance(a, slice):
            self.drop(int(a))
        else:
            raise TypeError("Unsupported index for SparsePairCounter.")

    def state(self) -> dict:
        return {"pairs": [(j, k, c) for (j, k), c in self._c.items()]}

    def load_state(self, state: dict) -> None:
        self._c = {(int(j), int(k)): int(c) for j, k, c in state.get("pairs", [])}

    def load_dense(self, dense: torch.Tensor) -> None:
        """Import a legacy [N, N] persistence buffer."""
        a, b = dense.triu(1).nonzero(as_tuple=True)
        vals = dense[a, b].tolist()
        self._c = {(int(j), int(k)): int(c) for j, k, c in zip(a.tolist(), b.tolist(), vals)}

    def sum(self) -> torch.Tensor:
        """Total of all counts, as a tensor (dense-buffer compatibility)."""
        return torch.tensor(sum(self._c.values()), dtype=torch.long)

    def nbytes(self) -> int:
        return len(self._c) * 3 * 8


@torch.no_grad()
def advance_and_rank(idx, gram, tau, counter, patience, max_slots):
    """Advance persistence and return (ranked ready pairs, candidate count).

    Ranking is by descending Gram value, ties broken by the lowest flat index
    j * max_slots + k, which matches argmax over the dense masked score matrix.
    Pairs touching a slot that merged earlier in the epoch must be skipped by
    the caller; every other pair's Gram value is unchanged by a merge.
    """
    a, b = (gram > tau).triu(1).nonzero(as_tuple=True)
    js, ks = idx[a].tolist(), idx[b].tolist()
    gs = gram[a, b].tolist()
    counter.advance(list(zip(js, ks)), patience)
    ranked = sorted(
        (-g, j * max_slots + k, j, k)
        for g, j, k in zip(gs, js, ks)
        if counter.get((j, k)) >= patience
    )
    return [(j, k) for _, _, j, k in ranked], len(js)


@torch.no_grad()
def active_global_responsibilities(
    query, values, center, mask, *, beta_write=5.0, normalization_epsilon=1e-8
):
    """Global write responsibilities over active slots only.

    Returns (idx, responsibilities [B, k], similarities [B, k]). Equal to the
    active columns of masked_global_responsibilities, without the [B, N] work.
    """
    beta = validate_beta(beta_write)
    eps = validate_normalization_epsilon(normalization_epsilon)
    if mask.ndim != 1 or mask.shape[0] != values.shape[0]:
        raise ValueError("mask must have shape [num_memories].")
    idx = mask.bool().nonzero().flatten()
    if idx.numel() == 0:
        raise ValueError("At least one prototype must be active.")
    q_centered = query - center
    m_centered = values[idx] - center
    if not torch.isfinite(q_centered).all() or not torch.isfinite(m_centered).all():
        raise FloatingPointError("Nonfinite centered query or active memory.")
    q_norm = F.normalize(q_centered, dim=-1, eps=eps)
    m_norm = F.normalize(m_centered, dim=-1, eps=eps)
    sims = q_norm @ m_norm.T
    logits = beta * sims
    logits = logits - logits.amax(dim=-1, keepdim=True)
    return idx, torch.softmax(logits, dim=-1), sims
