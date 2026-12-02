"""Functional Hopfield retrieval operations.

Implements the pure one-step modern Hopfield retrieval equation:

    weights = softmax(beta * query @ memory.T)
    retrieved = weights @ memory

and optional multi-step retrieval, which repeats the one-step update:

    q_{t+1} = HopfieldRetrieval(q_t, M)

The function in this file is intentionally independent from nn.Module so it can
be tested directly and reused by HopfieldMemory.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Literal, overload

import torch
import torch.nn.functional as F

from .api import (
    positive_int,
    validate_beta,
    validate_normalization_epsilon,
    validate_query_memory,
)


def _normalize_for_scores(
    query: torch.Tensor,
    memory: torch.Tensor,
    *,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize query and memory only for similarity scoring.

    The retrieved vector is still computed from the original memory vectors.
    This keeps normalization from changing the memory values themselves.
    """

    query_norm = F.normalize(query, p=2, dim=-1, eps=eps)
    memory_norm = F.normalize(memory, p=2, dim=-1, eps=eps)
    return query_norm, memory_norm


def squared_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Pairwise squared Euclidean distances between rows of two feature tensors."""
    return torch.cdist(a, b, compute_mode="donot_use_mm_for_euclid_dist").square()


def read_from_logits(logits: torch.Tensor, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Retrieve raw values [K,V] from per-query logits [B,K], including any log priors."""
    weights = logits.softmax(dim=-1)
    return weights @ values, weights


def unit_rows(rows: torch.Tensor) -> torch.Tensor:
    """Normalize nonzero vectors along their last dimension and preserve zero vectors."""
    norms = rows.norm(dim=-1, keepdim=True)
    return rows / torch.where(norms > 0, norms, 1)


def hopfield_retrieve(
    query: torch.Tensor,
    memory: torch.Tensor,
    *,
    beta: float = 1.0,
    normalize: bool = False,
    log_prior: torch.Tensor | None = None,
    key_query: torch.Tensor | None = None,
    key_memory: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run one-step modern Hopfield retrieval.

    Args:
        query:
            Query tensor with shape [batch_size, dim].
        memory:
            Memory bank tensor with shape [num_memories, dim].
            Each row is one stored pattern.
        beta:
            Finite positive retrieval sharpness. Larger beta produces sharper
            memory selection.
        normalize:
            If True, query and memory are L2-normalized for similarity scoring.
            The retrieved vector is still computed from the original memory.
        log_prior:
            Optional finite additive log weight per memory slot, shape [num_memories].
        key_query, key_memory:
            Optional [batch, key_dim] / [num_memories, key_dim] tensors (both or neither).
            If given, similarities are scored between key_query and key_memory
            instead of query and memory; the output is still weights @ memory.
            Separates where to look (keys, e.g. the raw input) from what to read
            (values, e.g. latent codes).

    Returns:
        retrieved:
            Retrieved memory vectors with shape [batch_size, dim].
        weights:
            Softmax memory weights with shape [batch_size, num_memories].

    Formula:
        scores = beta * query @ memory.T
        weights = softmax(scores)
        retrieved = weights @ memory
    """

    beta = validate_beta(beta)

    validate_query_memory(query=query, memory=memory)

    if (key_query is None) != (key_memory is None):
        raise ValueError("key_query and key_memory must be given together.")
    if key_query is not None and key_memory is not None:
        if (
            key_query.ndim != 2
            or key_memory.ndim != 2
            or key_query.shape[0] != query.shape[0]
            or key_memory.shape[0] != memory.shape[0]
            or key_query.shape[1] != key_memory.shape[1]
        ):
            raise ValueError(
                "key_query must be [batch, key_dim] and key_memory [num_memories, key_dim]; "
                f"got {tuple(key_query.shape)} and {tuple(key_memory.shape)}."
            )

    input_dtype = query.dtype
    working_dtype = (
        torch.float32
        if input_dtype in (torch.float16, torch.bfloat16)
        else input_dtype
    )
    query_work = query.to(dtype=working_dtype)
    memory_work = memory.to(dtype=working_dtype)

    score_query = query_work if key_query is None else key_query.to(dtype=working_dtype)
    score_memory = memory_work if key_memory is None else key_memory.to(dtype=working_dtype)

    if normalize:
        query_for_scores, memory_for_scores = _normalize_for_scores(
            score_query, score_memory
        )
    else:
        query_for_scores, memory_for_scores = score_query, score_memory

    similarities = torch.matmul(query_for_scores, memory_for_scores.transpose(0, 1))
    # Center before beta scaling to prevent positive overflow without changing softmax.
    similarities = similarities - similarities.amax(dim=-1, keepdim=True)
    scores = beta * similarities
    if log_prior is not None:
        if log_prior.shape != (memory.shape[0],):
            raise ValueError("log_prior must contain one log weight per memory slot.")
        prior = log_prior.to(scores)
        if not torch.isfinite(prior).all():
            raise ValueError("log_prior must contain finite log weights.")
        scores = scores + prior
    retrieved_work, weights_work = read_from_logits(scores, memory_work)

    return (
        retrieved_work.to(dtype=input_dtype),
        weights_work.to(dtype=input_dtype),
    )


@overload
def multi_step_retrieve(
    query: torch.Tensor,
    memory: torch.Tensor,
    *,
    beta: float = ...,
    num_updates: int = ...,
    normalize: bool = ...,
    log_prior: torch.Tensor | None = ...,
    unit_state: bool = ...,
    key_query: torch.Tensor | None = ...,
    key_memory: torch.Tensor | None = ...,
    gate_center: float | None = ...,
    gate_scale: float = ...,
    return_states: Literal[False] = ...,
) -> tuple[torch.Tensor, torch.Tensor]: ...


@overload
def multi_step_retrieve(
    query: torch.Tensor,
    memory: torch.Tensor,
    *,
    beta: float = ...,
    num_updates: int = ...,
    normalize: bool = ...,
    log_prior: torch.Tensor | None = ...,
    unit_state: bool = ...,
    key_query: torch.Tensor | None = ...,
    key_memory: torch.Tensor | None = ...,
    gate_center: float | None = ...,
    gate_scale: float = ...,
    return_states: Literal[True],
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]: ...


def multi_step_retrieve(
    query: torch.Tensor,
    memory: torch.Tensor,
    *,
    beta: float = 1.0,
    num_updates: int = 1,
    normalize: bool = False,
    log_prior: torch.Tensor | None = None,
    unit_state: bool = False,
    key_query: torch.Tensor | None = None,
    key_memory: torch.Tensor | None = None,
    gate_center: float | None = None,
    gate_scale: float = 1.0,
    return_states: bool = False,
) -> (
    tuple[torch.Tensor, torch.Tensor]
    | tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]
):
    """Run repeated Hopfield retrieval: q0 -> q1 -> ... -> qT.

    Args:
        query:
            Initial query q0 with shape [batch_size, dim].
        memory:
            Memory bank with shape [num_memories, dim].
        beta:
            Retrieval sharpness (positive).
        num_updates:
            Number of retrieval steps T (positive integer). Default 1
            reproduces plain one-step retrieval.
        normalize:
            Passed to every one-step retrieval (scoring-only normalization).
        log_prior:
            Optional fixed log weight per memory slot for all iterations.
        unit_state:
            Normalize each updated state. A zero resultant retains its previous state.
        key_query, key_memory:
            Optional separate scoring keys, see hopfield_retrieve.
        gate_center, gate_scale:
            Novelty gate. None (default) = plain retrieval. Otherwise with e = ||q0 - qT||
            per sample: g = sigmoid((e - gate_center) / gate_scale) and
            out = q0 + g * (qT - q0): queries already close to memory (clean) are left
            almost untouched, queries far from memory (corrupted) are replaced.
            Get both numbers from calibrate_novelty_gate on clean data.
        return_states:
            If True, also return the list [q0, q1, ..., qT] for debugging.

    Returns:
        retrieved:
            Final state qT with shape [batch_size, dim].
        weights:
            Softmax weights from the last step, shape [batch_size, num_memories].
        states:
            Only if return_states=True: list of T + 1 tensors, q0 first.
    """

    if isinstance(num_updates, bool) or not isinstance(num_updates, int) or num_updates <= 0:
        raise ValueError(f"num_updates must be a positive integer, got {num_updates!r}.")

    if gate_center is not None and gate_scale <= 0:
        raise ValueError(f"gate_scale must be positive, got {gate_scale!r}.")

    state = query
    states: list[torch.Tensor] | None = [query] if return_states else None
    weights: torch.Tensor | None = None

    for _ in range(num_updates):
        retrieved, weights = hopfield_retrieve(
            query=state,
            memory=memory,
            beta=beta,
            normalize=normalize,
            log_prior=log_prior,
            key_query=key_query,
            key_memory=key_memory,
        )
        state = (torch.where(retrieved.norm(dim=-1, keepdim=True) > 0, unit_rows(retrieved), state)
                 if unit_state else retrieved)
        if states is not None:
            states.append(state)

    # num_updates > 0 is validated above, so the loop ran at least once.
    assert weights is not None

    if gate_center is not None:
        residual = torch.linalg.vector_norm(state - query, dim=-1, keepdim=True)
        gate = torch.sigmoid((residual - gate_center) / gate_scale)
        state = query + gate * (state - query)
        if states is not None:
            states[-1] = state

    if states is not None:
        return state, weights, states
    return state, weights


@torch.no_grad()
def centered_retrieve(
    query: torch.Tensor,
    values: torch.Tensor,
    center: torch.Tensor,
    *,
    beta: float = 5.0,
    num_updates: int = 1,
    normalization_epsilon: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Score centered directions and return a convex combination of RAW values."""

    validate_query_memory(query, values)
    eps = validate_normalization_epsilon(normalization_epsilon)
    if center.shape != (query.shape[1],):
        raise ValueError("center must have shape [dim].")
    q, m = query - center, values - center
    if not torch.isfinite(q).all() or not torch.isfinite(m).all():
        raise FloatingPointError("Nonfinite centered query or memory.")
    qnorm, mnorm = q.norm(dim=-1), m.norm(dim=-1)
    if (
        not torch.isfinite(qnorm).all()
        or not torch.isfinite(mnorm).all()
        or (mnorm <= eps).any()
    ):
        raise FloatingPointError(
            "Invalid centered query norm or degenerate memory key."
        )
    positive_int("num_updates", num_updates)
    views = F.normalize(m, dim=-1, eps=eps)
    raw = query
    for _ in range(num_updates):
        query_view = F.normalize(raw - center, dim=-1, eps=eps)
        _, weights = hopfield_retrieve(
            query_view, views, beta=beta, normalize=False
        )
        raw = weights @ values
    if not torch.isfinite(raw).all() or not torch.isfinite(weights).all():
        raise FloatingPointError("Nonfinite retrieval output.")
    return raw, weights


def kmeans_prototypes(
    x: torch.Tensor,
    k: int,
    *,
    generator: torch.Generator,
    iters: int = 25,
) -> torch.Tensor:
    """Seeded k-means++ / Lloyd on rows of x [N, D]; returns centroids [k, D]."""

    if k >= x.shape[0]:
        raise ValueError(
            f"k ({k}) must be smaller than the number of points ({x.shape[0]})."
        )
    first = torch.randint(0, x.shape[0], (1,), generator=generator)
    centroids = x[first]
    while centroids.shape[0] < k:
        d2 = torch.cdist(x, centroids).min(dim=1).values.pow(2)
        nxt = torch.multinomial(d2 / d2.sum(), 1, generator=generator)
        centroids = torch.cat([centroids, x[nxt]])
    for _ in range(iters):
        assign = torch.cdist(x, centroids).argmin(dim=1)
        for j in range(k):
            members = x[assign == j]
            if members.shape[0] > 0:
                centroids[j] = members.mean(dim=0)
    return centroids


@torch.no_grad()
def masked_centered_retrieve(
    query: torch.Tensor,
    values: torch.Tensor,
    center: torch.Tensor,
    mask: torch.Tensor,
    *,
    beta: float = 5.0,
    num_updates: int = 1,
    normalization_epsilon: float = 1e-8,
    similarity: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Retrieve raw prototypes using centered cosine or a domain-specific score.

    similarity(query, active_values) returns [batch_size, active_count] scores,
    with larger scores indicating better matches. Each read applies beta and
    softmax to those scores and mixes the original active values.
    """

    validate_query_memory(query, values)
    eps = validate_normalization_epsilon(normalization_epsilon)
    if mask.ndim != 1 or mask.shape[0] != values.shape[0]:
        raise ValueError("mask must have shape [num_memories].")
    active_mask = mask.bool()
    if not active_mask.any():
        raise ValueError("At least one prototype must be active for retrieval.")

    active_values = values[active_mask]
    if not torch.isfinite(query).all() or not torch.isfinite(active_values).all():
        raise FloatingPointError("Nonfinite query or active memory.")
    if similarity is None:
        views = F.normalize(active_values - center, dim=-1, eps=eps)

    raw = query
    weights = torch.zeros(
        query.shape[0],
        values.shape[0],
        dtype=query.dtype,
        device=query.device,
    )
    for _ in range(num_updates):
        if similarity is None:
            scores = F.normalize(raw - center, dim=-1, eps=eps) @ views.T
        else:
            scores = similarity(raw, active_values)
            if not isinstance(scores, torch.Tensor) or not scores.is_floating_point():
                raise TypeError("similarity must return a floating-point tensor.")
            if scores.shape != (query.shape[0], active_values.shape[0]):
                raise ValueError("similarity must return scores of shape [batch_size, active_count].")
            scores = scores.to(query)
        active_weights = torch.softmax(beta * scores, dim=-1)
        raw = active_weights @ active_values
        weights[:, active_mask] = active_weights
    if not torch.isfinite(raw).all() or not torch.isfinite(weights).all():
        raise FloatingPointError("Nonfinite masked retrieval output.")
    return raw, weights


@torch.no_grad()
def principal_split_direction(
    members: torch.Tensor,
    fallback_dim: int,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute first principal component direction of assigned embeddings S_{j,n}."""

    if members.shape[0] >= 2:
        centered = members - members.mean(dim=0, keepdim=True)
        cov_scale = centered.norm(dim=-1).mean()
        if torch.isfinite(cov_scale) and cov_scale > eps:
            try:
                _, s, vh = torch.linalg.svd(centered, full_matrices=False)
                direction = vh[0]
                scale = s[0] / math.sqrt(max(members.shape[0] - 1, 1))
                if torch.isfinite(direction).all() and scale > eps:
                    return F.normalize(direction, dim=-1, eps=eps) * scale
            except RuntimeError:
                pass
    unit = torch.zeros(
        fallback_dim, dtype=members.dtype, device=members.device
    )
    unit[0] = 1.0
    return unit


@torch.no_grad()
def centered_cosine_similarity(
    query: torch.Tensor,
    values: torch.Tensor,
    center: torch.Tensor,
    *,
    normalization_epsilon: float = 1e-8,
) -> torch.Tensor:
    """Compute centered cosine similarity matrix s_ij = z_tilde_i^T M_tilde_j."""

    validate_query_memory(query, values)
    eps = validate_normalization_epsilon(normalization_epsilon)
    if center.shape != (query.shape[1],):
        raise ValueError("center must have shape [dim].")
    q_norm = F.normalize(query - center, dim=-1, eps=eps)
    m_norm = F.normalize(values - center, dim=-1, eps=eps)
    return q_norm @ m_norm.T


@torch.no_grad()
def _active_write_responsibilities(
    query: torch.Tensor,
    active_values: torch.Tensor,
    center: torch.Tensor,
    beta_write: float,
    normalization_epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    q = query - center
    m = active_values - center
    if not torch.isfinite(q).all() or not torch.isfinite(m).all():
        raise FloatingPointError("Nonfinite centered query or active memory.")
    queries = F.normalize(q, dim=-1, eps=normalization_epsilon)
    keys = F.normalize(m, dim=-1, eps=normalization_epsilon)
    similarities = queries @ keys.T
    logits = beta_write * similarities
    return torch.softmax(logits - logits.amax(dim=-1, keepdim=True), dim=-1), similarities


@torch.no_grad()
def masked_global_responsibilities(
    query: torch.Tensor,
    values: torch.Tensor,
    center: torch.Tensor,
    mask: torch.Tensor,
    *,
    beta_write: float = 5.0,
    normalization_epsilon: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute global write responsibilities r_ij over all active slots."""

    beta = validate_beta(beta_write)
    eps = validate_normalization_epsilon(normalization_epsilon)
    if mask.ndim != 1 or mask.shape[0] != values.shape[0]:
        raise ValueError("mask must have shape [num_memories].")
    active_mask = mask.bool()
    if not active_mask.any():
        raise ValueError("At least one prototype must be active.")

    weights, scores = _active_write_responsibilities(query, values[active_mask], center, beta, eps)
    similarities = scores.new_zeros((query.shape[0], len(values)))
    responsibilities = torch.zeros_like(similarities)
    similarities[:, active_mask] = scores
    responsibilities[:, active_mask] = weights
    return responsibilities, similarities


@torch.no_grad()
def masked_gram_matrix(
    values: torch.Tensor,
    center: torch.Tensor,
    mask: torch.Tensor,
    *,
    normalization_epsilon: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute normalized active prototype keys M_tilde and Gram matrix G = M_tilde M_tilde^T."""

    eps = validate_normalization_epsilon(normalization_epsilon)
    if values.ndim != 2 or center.shape != (values.shape[1],):
        raise ValueError("values must be [N, D] and center must be [D].")
    if mask.ndim != 1 or mask.shape[0] != values.shape[0]:
        raise ValueError("mask must have shape [N].")
    active = mask.bool()
    keys = torch.zeros_like(values)
    slots = active.nonzero().flatten()
    active_keys = F.normalize(values[slots] - center, dim=-1, eps=eps)
    keys[slots] = active_keys
    active_gram = active_keys @ active_keys.T
    gram = active_gram.new_zeros((len(values), len(values)))
    gram[slots[:, None], slots] = active_gram
    return keys, gram


@torch.no_grad()
def online_similarity_penalty_step(
    values: torch.Tensor,
    center: torch.Tensor,
    mask: torch.Tensor,
    *,
    tau_sim: float = 0.85,
    lambda_sim: float = 0.05,
    normalization_epsilon: float = 1e-8,
    scale_by_norm: bool = False,
) -> tuple[torch.Tensor, float]:
    """Apply Section 5.7 masked online similarity repulsion to detached prototype values."""

    eps = validate_normalization_epsilon(normalization_epsilon)
    active = mask.bool()
    updated = values.detach().clone()
    active_updated, loss = _active_similarity_penalty_step(
        values[active], center, tau_sim, lambda_sim, eps, scale_by_norm,
    )
    updated[active] = active_updated
    return updated, loss


@torch.no_grad()
def _active_similarity_penalty_step(
    active_values: torch.Tensor,
    center: torch.Tensor,
    tau_sim: float,
    lambda_sim: float,
    eps: float,
    scale_by_norm: bool,
) -> tuple[torch.Tensor, float]:
    if lambda_sim < 0.0 or not math.isfinite(lambda_sim):
        raise ValueError("lambda_sim must be finite and nonnegative.")
    if lambda_sim == 0.0 or len(active_values) < 2:
        return active_values, 0.0
    eff_lambda = float(lambda_sim)
    if scale_by_norm:
        mean_sq_norm = float(
            (active_values - center).pow(2).sum(dim=-1).mean().item()
        )
        eff_lambda = eff_lambda * max(mean_sq_norm, eps)

    with torch.enable_grad():
        m_var = active_values.detach().requires_grad_(True)
        keys = F.normalize(m_var - center.detach(), dim=-1, eps=eps)
        gram = keys @ keys.T
        diagonal = torch.eye(len(keys), dtype=torch.bool, device=keys.device)
        excess = torch.relu(gram - tau_sim).masked_fill(diagonal, 0)
        loss = 0.5 * excess.pow(2).sum()
        (grad,) = torch.autograd.grad(loss, m_var)

    return active_values - eff_lambda * grad, float(loss.detach().item())


def split_eigensystem(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Ascending eigenvalues and leading direction of a symmetric split matrix."""
    # Concentrated responsibilities can produce many zero eigenvalues. CUDA
    # 11.8's eigh can fail on these matrices. Use LAPACK for the epoch-level
    # split and copy back only the spectrum and the leading direction.
    solver_input = matrix.cpu() if matrix.is_cuda else matrix
    values, vectors = torch.linalg.eigh(solver_input)
    return values.to(matrix.device), vectors[:, -1].contiguous().to(matrix.device)


@torch.no_grad()
def weighted_spectral_fission(
    embeddings: torch.Tensor | None = None,
    weights_a: torch.Tensor | None = None,
    *,
    split_scale: float | None = 0.25,
    center: torch.Tensor | None = None,
    tau_sim: float = 0.85,
    eps: float = 1e-8,
    weighted_mean: torch.Tensor | None = None,
    cov_matrix: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Section 6.5 responsibility-weighted spectral fission along leading PC of Sigma_j."""

    if weighted_mean is None or cov_matrix is None:
        if embeddings is None or weights_a is None:
            raise ValueError(
                "Provide either (embeddings, weights_a) or (weighted_mean, cov_matrix)."
            )
        w = weights_a.to(dtype=embeddings.dtype, device=embeddings.device).clamp_min(0.0)
        w_sum = float(w.sum().item())
        if w_sum <= eps:
            mean = embeddings.mean(dim=0)
            dim = embeddings.shape[1]
            cov = torch.zeros(dim, dim, dtype=embeddings.dtype, device=embeddings.device)
        else:
            w = w / w_sum
            mean = (w.unsqueeze(-1) * embeddings).sum(dim=0)
            centered = embeddings - mean.unsqueeze(0)
            weighted_centered = torch.sqrt(w).unsqueeze(-1) * centered
            cov = weighted_centered.T @ weighted_centered
    else:
        mean = weighted_mean
        cov = cov_matrix

    sym_cov = 0.5 * (cov + cov.T)
    eigvals, direction = split_eigensystem(sym_cov)
    # eigh returns ascending eigenvalues; reverse to descending order.
    eigvals_desc = torch.flip(eigvals, dims=[0]).clamp_min(0.0)
    result = _spectral_children(mean, eigvals_desc, direction, split_scale, center, tau_sim, eps)
    result["covariance"] = sym_cov
    return result


@torch.no_grad()
def sample_space_fission(
    embeddings: torch.Tensor,
    weights_a: torch.Tensor,
    *,
    split_scale: float | None = 0.25,
    center: torch.Tensor | None = None,
    tau_sim: float = 0.85,
    eps: float = 1e-8,
) -> dict[str, Any]:
    """Compute the same principal split from the sample Gram matrix for wide vectors."""
    weights = weights_a.to(embeddings).clamp_min(0)
    mass = weights.sum()
    if mass.item() <= eps:
        mean = embeddings.mean(0)
        eigenvalues = embeddings.new_zeros(1)
        direction = torch.zeros_like(mean)
    else:
        weights = weights / mass
        mean = weights @ embeddings
        centered = weights.sqrt().unsqueeze(1) * (embeddings - mean)
        eigenvalues, sample_direction = split_eigensystem(centered @ centered.T)
        eigenvalues = eigenvalues.flip(0).clamp_min(0)
        # Lift the leading sample-space eigenvector back into feature space.
        direction = centered.T @ sample_direction
        if eigenvalues[0] > 0:
            direction = direction / eigenvalues[0].sqrt()
    return _spectral_children(mean, eigenvalues, direction, split_scale, center, tau_sim, eps)


def _spectral_children(
    mean: torch.Tensor,
    eigvals_desc: torch.Tensor,
    u1: torch.Tensor,
    split_scale: float | None,
    center: torch.Tensor | None,
    tau_sim: float,
    eps: float,
) -> dict[str, Any]:
    lambda1 = float(eigvals_desc[0].item())
    lambda2 = float(eigvals_desc[1].item()) if eigvals_desc.numel() > 1 else 0.0
    trace_cov = float(eigvals_desc.sum().item())
    anisotropy = lambda1 / (trace_cov + eps)
    sigma1 = math.sqrt(max(lambda1, 0.0))
    if split_scale is None:
        centered_ref = mean - center if center is not None else mean
        eff_split_scale = auto_split_scale(
            float(centered_ref.norm().item()),
            sigma1,
            tau_sim=tau_sim,
            eps=eps,
        )
    else:
        eff_split_scale = float(split_scale)
    delta = eff_split_scale * sigma1 * u1
    child_a = mean + delta
    child_b = mean - delta

    return {
        "mean": mean,
        "lambda1": lambda1,
        "lambda2": lambda2,
        "trace": trace_cov,
        "anisotropy": anisotropy,
        "sigma1": sigma1,
        "u1": u1,
        "split_scale": eff_split_scale,
        "delta": delta,
        "displacement_norm": float(delta.norm().item()),
        "child_a": child_a,
        "child_b": child_b,
    }


def auto_hopfield_betas(dim: int, active_count: int) -> tuple[float, float]:
    """Analytical inverse temperatures scaled by sphere dimension sqrt(D) and log(K_active)."""

    root_d = math.sqrt(max(dim, 1))
    log_k = math.log(max(active_count, 2))
    beta_read = root_d + log_k
    beta_write = 1.5 * root_d + log_k
    return beta_read, beta_write


def auto_support_thresholds(
    num_samples: int,
    active_count: int,
    dim: int,
) -> tuple[float, float, float]:
    """Self-scaling (tau_support, tau_eff, n_kish_min) from sample count M and K_active."""

    k = max(active_count, 1)
    fair_share = float(num_samples) / float(k)
    tau_support = 0.05 * fair_share
    # Concentrated small cluster has S_j <= N_j; diffuse floor scales as 1 / K_active.
    tau_eff = tau_support * min(0.5, 2.0 / float(max(k, 2)))
    n_kish_min = max(2.0, min(2.0 * math.sqrt(max(dim, 1)), 0.10 * fair_share))
    return tau_support, tau_eff, n_kish_min


def auto_split_scale(
    centered_parent_norm: float,
    sigma1: float,
    *,
    tau_sim: float = 0.85,
    eps: float = 1e-8,
) -> float:
    """Analytical split scale placing newborn children at cosine similarity ~ tau_sim < tau_coal."""

    ts = max(0.0, min(0.999, float(tau_sim)))
    angular_factor = math.sqrt((1.0 - ts) / (1.0 + ts))
    raw_scale = (float(centered_parent_norm) / (float(sigma1) + eps)) * angular_factor
    return max(0.1, min(2.0, raw_scale))


def auto_smoothing_alpha(prune_patience: int) -> float:
    """EMA support smoothing coefficient coupled to starvation patience T_prune: 1 - 1/T_prune."""

    return 1.0 - 1.0 / float(max(int(prune_patience), 1))



def calibrate_novelty_gate(
    query: torch.Tensor,
    memory: torch.Tensor,
    *,
    beta: float = 1.0,
    normalize: bool = False,
    key_query: torch.Tensor | None = None,
    key_memory: torch.Tensor | None = None,
    strictness: float = 1.0,
    sharpness: float = 1.0,
) -> tuple[float, float]:
    """Calibrate (gate_center, gate_scale) for ``multi_step_retrieve`` from CLEAN queries.

    Runs one-step retrieval on clean calibration queries (e.g. training
    embeddings) and looks at e = ||q - retrieved||:
        median, spread = median(e), p90(e) - median(e)
        gate_center = median + strictness * spread
        gate_scale  = spread / sharpness

    A larger ``strictness`` leaves more clean inputs untouched (and repairs a
    little less of mildly corrupted ones); ``sharpness`` makes the switch
    harder. No corrupted data is needed. Use the same beta / normalize / keys
    that the gated read will use.
    """

    with torch.no_grad():
        retrieved, _ = hopfield_retrieve(
            query,
            memory,
            beta=beta,
            normalize=normalize,
            key_query=key_query,
            key_memory=key_memory,
        )
        residual = torch.linalg.vector_norm((query - retrieved).float(), dim=-1)
        median = residual.median()
        spread = (torch.quantile(residual, 0.9) - median).clamp_min(1e-6)
        return (
            float(median + strictness * spread),
            float(spread / sharpness),
        )



def _coverage(query: torch.Tensor, retrieved: torch.Tensor) -> torch.Tensor:
    """Fraction of the retrieved vector's mass that the query already contains."""

    num = (query * retrieved).sum(dim=-1)
    den = (retrieved * retrieved).sum(dim=-1).clamp_min(1e-6)
    return num / den


def _fill_scores(query: torch.Tensor, memory: torch.Tensor, beta: float):
    q, m = query.float(), memory.float()
    sims = torch.nn.functional.normalize(q, dim=-1, eps=1e-8) @ torch.nn.functional.normalize(
        m, dim=-1, eps=1e-8
    ).T
    weights = torch.softmax(beta * sims, dim=-1)
    return q, weights, weights @ m


def fill_read(
    query: torch.Tensor,
    memory: torch.Tensor,
    *,
    beta: float = 20.0,
    tau: float = 0.5,
    temperature: float = 0.2,
    gate_center: float | None = None,
    gate_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Preserve-and-complete read for sparse, non-negative data (e.g. MNIST pixels).

    Plain retrieval replaces the whole query by a weighted sum of memories, which
    changes clean inputs. Here the query is kept wherever it has evidence (bright
    entries) and only low entries are filled from the retrieved vector:

        fill = sigmoid((tau - q) / temperature)          # ~1 where q is dark / missing
        out  = q + gate * fill * (retrieved - q)

    Scores use UNCENTERED cosine similarity, so dark entries carry no evidence.
    ``gate`` (optional, per sample) is sigmoid((gate_center - coverage) / gate_scale),
    where coverage = <q, r> / <r, r> is the fraction of the retrieved vector's mass
    already present in q. Clean inputs have high coverage -> gate ~ 0 -> output ~ q;
    damaged inputs have low coverage -> gate ~ 1 -> missing parts are filled.
    Get gate_center / gate_scale from ``calibrate_coverage_gate`` on clean data.

    Only valid when "dark" means "missing" (non-negative, sparse data). Not for
    natural images (CIFAR-10): there a prototype read does not beat the autoencoder.

    Returns:
        out: [batch, dim], weights: [batch, num_memories]
    """

    if query.ndim != 2 or memory.ndim != 2 or query.shape[1] != memory.shape[1]:
        raise ValueError(
            "query must be [batch, dim] and memory [num_memories, dim]; "
            f"got {tuple(query.shape)} and {tuple(memory.shape)}."
        )
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature!r}.")
    if gate_center is not None and gate_scale <= 0:
        raise ValueError(f"gate_scale must be positive, got {gate_scale!r}.")

    q, weights, retrieved = _fill_scores(query, memory, beta)
    fill = torch.sigmoid((tau - q) / temperature)
    if gate_center is not None:
        gate = torch.sigmoid((gate_center - _coverage(q, retrieved)) / gate_scale)
        fill = fill * gate.unsqueeze(-1)
    out = q + fill * (retrieved - q)
    return out.to(query.dtype), weights


def calibrate_coverage_gate(
    query: torch.Tensor,
    memory: torch.Tensor,
    *,
    beta: float = 20.0,
    strictness: float = 1.0,
    sharpness: float = 2.0,
) -> tuple[float, float]:
    """Calibrate (gate_center, gate_scale) for ``fill_read`` from CLEAN queries only.

        median, spread = median(c), median(c) - p10(c)      (c = coverage)
        gate_center = median - strictness * spread
        gate_scale  = spread / sharpness

    Larger ``strictness`` leaves more clean inputs untouched (and repairs slightly
    less of mildly damaged ones). No corrupted data is needed.
    """

    with torch.no_grad():
        q, _, retrieved = _fill_scores(query, memory, beta)
        cov = _coverage(q, retrieved)
        median = cov.median()
        spread = (median - torch.quantile(cov, 0.1)).clamp_min(1e-6)
        return float(median - strictness * spread), float(spread / sharpness)



def prototype_class_mass(
    query: torch.Tensor,
    memory: torch.Tensor,
    labels: torch.Tensor,
    *,
    num_classes: int | None = None,
    beta: float = 50.0,
    center: torch.Tensor | None = None,
) -> torch.Tensor:
    """Softmax mass each class receives from the prototypes: [batch, num_classes].

    Scores are cosine similarities (optionally after subtracting ``center``, e.g. the
    mean of the training embeddings), scaled by ``beta`` and passed through softmax;
    the weights of prototypes that share a label are summed. Rows sum to 1.
    """

    if query.ndim != 2 or memory.ndim != 2 or query.shape[1] != memory.shape[1]:
        raise ValueError(
            "query must be [batch, dim] and memory [num_memories, dim]; "
            f"got {tuple(query.shape)} and {tuple(memory.shape)}."
        )
    if labels.ndim != 1 or labels.shape[0] != memory.shape[0]:
        raise ValueError(f"labels must be [num_memories]; got {tuple(labels.shape)}.")
    labels = labels.long()
    classes = int(labels.max()) + 1 if num_classes is None else int(num_classes)
    if int(labels.min()) < 0 or int(labels.max()) >= classes:
        raise ValueError(f"labels must lie in [0, {classes}).")

    q, m = query.float(), memory.float()
    if center is not None:
        q, m = q - center.float(), m - center.float()
    nn_f = torch.nn.functional
    sims = nn_f.normalize(q, dim=-1, eps=1e-8) @ nn_f.normalize(m, dim=-1, eps=1e-8).T
    weights = torch.softmax(beta * sims, dim=-1)
    return weights @ nn_f.one_hot(labels, classes).to(weights.dtype)


def fusion_read(
    logits: torch.Tensor,
    query: torch.Tensor,
    memory: torch.Tensor,
    labels: torch.Tensor,
    *,
    beta: float = 50.0,
    lam: float = 0.25,
    center: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Late-fusion read: classifier log-probs + lam * log(prototype class mass).

    Unlike a read that REPLACES the embedding by a retrieved vector, the query and the
    classifier's own prediction are never overwritten, so clean inputs cannot be
    damaged; the memory only adds class evidence. ``lam = 0`` returns exactly
    ``log_softmax(logits)``. argmax over the result is the fused prediction.

    Args:
        logits: [batch, num_classes] classifier output for the (possibly noisy) input.
        query: [batch, dim] embedding the logits were computed from.
        memory, labels: [num_memories, dim] prototypes and their [num_memories] class ids.
        beta, lam: similarity sharpness and memory weight (tune on validation data).
        center: optional [dim] vector subtracted before cosine scoring.

    Returns:
        [batch, num_classes] fused log-scores.
    """

    if logits.ndim != 2 or logits.shape[0] != query.shape[0]:
        raise ValueError(
            f"logits must be [batch, num_classes] matching query; got {tuple(logits.shape)}."
        )
    if lam < 0:
        raise ValueError(f"lam must be non-negative, got {lam!r}.")
    mass = prototype_class_mass(
        query, memory, labels, num_classes=logits.shape[-1], beta=beta, center=center
    )
    return torch.log_softmax(logits.float(), dim=-1) + lam * torch.log(mass + eps)


@torch.no_grad()
def robust_ridge_read(
    query: torch.Tensor,
    memory: torch.Tensor,
    *,
    k: int = 48,
    ridge: float = 0.03,
    scale_above: float = 0.5,
    scale_below: float = 0.3,
    num_passes: int = 3,
    clip: tuple[float, float] | None = (0.0, 1.0),
    batch_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Robust local-regression read: explain the query by a few stored vectors, ignore entries that disagree.

    Plain retrieval returns a convex blend of memories, which blurs clean inputs. Here the query is fitted
    in the affine span of its ``k`` nearest memories (ridge regression), so a query that lies near the span
    is reproduced almost exactly instead of being averaged:

        pass 0:  fit q to its k nearest memories (centered cosine similarity)
        pass t:  trust_i = 1 / (1 + ((q_i - fit_i) / scale)^2)      # Cauchy weights, entries that disagree count less
                 re-select the neighbours using the current fit, refit q with the weighted ridge

    ``scale_above`` applies where the query is above the fit (isolated bright outliers, speckle) and
    ``scale_below`` where it is below the fit (erased or missing entries), so the two kinds of
    disagreement can be tolerated differently. Defaults come from tuning on MNIST pixels in [0, 1]
    (benchmarks/read_lab_x1.py); rescale them for data with a different range.

    This is an inference read: it runs without gradient tracking and returns a fitted vector, not a
    softmax mixture. It does not hold clean inputs fixed by itself; combine it with a novelty gate if the
    output must equal the query on clean data. The batch is processed in chunks of ``batch_size``
    because the fit gathers ``[batch, k, dim]`` memory rows.

    Args:
        query: [batch, dim]
        memory: [num_memories, dim]
        k: number of neighbours used for each fit (capped at ``num_memories``)
        ridge: ridge strength relative to the mean diagonal of the weighted Gram matrix (must be > 0)
        scale_above, scale_below: Cauchy scales for entries above / below the fit (must be > 0)
        num_passes: number of trust-weighted refits (0 gives the plain local ridge fit)
        clip: (low, high) clamp applied to every fit, or None for no clamp
        batch_size: rows of ``query`` processed at once

    Returns:
        out: [batch, dim], neighbours: [batch, k] indices of the memories used by the final fit
    """

    if query.ndim != 2 or memory.ndim != 2 or query.shape[1] != memory.shape[1]:
        raise ValueError(
            "query must be [batch, dim] and memory [num_memories, dim]; "
            f"got {tuple(query.shape)} and {tuple(memory.shape)}."
        )
    if ridge <= 0:
        raise ValueError(f"ridge must be positive, got {ridge!r}.")
    if scale_above <= 0 or scale_below <= 0:
        raise ValueError(f"scale_above and scale_below must be positive, got {scale_above!r}, {scale_below!r}.")
    if num_passes < 0:
        raise ValueError(f"num_passes must be non-negative, got {num_passes!r}.")
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size!r}.")
    k = min(k, memory.shape[0])
    if k < 2:
        raise ValueError(f"need k >= 2 and at least 2 memories, got k={k} and {memory.shape[0]} memories.")

    if query.shape[0] == 0:
        return query.clone(), torch.zeros(0, k, dtype=torch.long, device=query.device)

    work = torch.float64 if query.dtype == torch.float64 else torch.float32
    mem = memory.to(work)
    queries = query.to(work)
    centre_of_memory = mem.mean(0)
    unit = torch.nn.functional.normalize(mem - centre_of_memory, dim=-1)
    eye = torch.eye(k, dtype=work, device=mem.device)

    def neighbours(x: torch.Tensor) -> torch.Tensor:
        sims = torch.nn.functional.normalize(x - centre_of_memory, dim=-1) @ unit.T
        return sims.topk(k, dim=-1).indices

    def fit(q: torch.Tensor, idx: torch.Tensor, weights: torch.Tensor | None) -> torch.Tensor:
        rows = mem[idx]                                   # [b, k, d]
        centre = rows.mean(1)                             # [b, d]
        basis = rows - centre.unsqueeze(1)
        target = q - centre
        weighted = basis if weights is None else basis * weights.unsqueeze(1)
        gram = weighted @ basis.transpose(1, 2)           # [b, k, k]
        rhs = (weighted * target.unsqueeze(1)).sum(-1)    # [b, k]
        diag = gram.diagonal(dim1=1, dim2=2).mean(-1, keepdim=True).clamp_min(1e-6)
        gram = gram + (ridge * diag).unsqueeze(-1) * eye
        coef = torch.linalg.solve(gram, rhs.unsqueeze(-1)).squeeze(-1)
        out = centre + (coef.unsqueeze(-1) * basis).sum(1)
        return out if clip is None else out.clamp(clip[0], clip[1])

    def trust(diff: torch.Tensor) -> torch.Tensor:
        scale = scale_below + (scale_above - scale_below) * (diff > 0).to(diff.dtype)
        return 1.0 / (1.0 + (diff / scale) ** 2)

    outs, used = [], []
    for start in range(0, queries.shape[0], batch_size):
        q = queries[start:start + batch_size]
        idx = neighbours(q)
        out = fit(q, idx, None)
        for _ in range(num_passes):
            idx = neighbours(out)
            out = fit(q, idx, trust(q - out))
        outs.append(out)
        used.append(idx)
    return torch.cat(outs).to(query.dtype), torch.cat(used)
