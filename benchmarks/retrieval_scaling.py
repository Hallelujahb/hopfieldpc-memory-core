"""How retrieval cost grows with the number of stored memories.

The memory bank is ``num_classes * prototypes_per_class`` rows, so a lookup
costs O(batch * num_memories * dim) per update and every update materializes a
[batch, num_memories] score matrix. This script measures that on the current
machine so the question "is the lookup a bottleneck at my scale?" has numbers
behind it instead of a guess.

    python -m benchmarks.retrieval_scaling
    python -m benchmarks.retrieval_scaling --sizes 80 1000 10000 100000 --dim 128
    python -m benchmarks.retrieval_scaling --quick

Timings are wall-clock medians on whatever device PyTorch picks up (CPU unless
--device is given). They are only comparable within one run on one machine.
"""

from __future__ import annotations

import argparse
import statistics
import time
from collections.abc import Callable, Sequence

import torch

from hopfieldpc import HopfieldMemory, multi_step_retrieve


def _median_ms(
    fn: Callable[[], object], *, repeats: int, device: torch.device
) -> float:
    fn()  # warm-up
    times = []
    for _ in range(repeats):
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1e3)
    return statistics.median(times)


def _time_size(
    n: int,
    *,
    batch: int,
    dim: int,
    beta: float,
    steps: int,
    repeats: int,
    device: torch.device,
) -> dict[str, float]:
    query = torch.randn(batch, dim, device=device)
    memory = torch.randn(n, dim, device=device)
    plain = HopfieldMemory(dim, beta=beta, return_diagnostics=False)
    with_diag = HopfieldMemory(dim, beta=beta, return_diagnostics=True)

    def time_it(fn: Callable[[], object]) -> float:
        with torch.no_grad():
            return _median_ms(fn, repeats=repeats, device=device)

    return {
        "num_memories": n,
        "bank_mb": n * dim * 4 / 1e6,
        "score_matrix_mb": batch * n * 4 / 1e6,
        "retrieve_ms": time_it(lambda: plain(query, memory)),
        "with_diagnostics_ms": time_it(lambda: with_diag(query, memory)),
        "multi_step_ms": time_it(
            lambda: multi_step_retrieve(query, memory, beta=beta, num_updates=steps)
        ),
    }


def run(
    sizes: Sequence[int],
    *,
    batch: int,
    dim: int,
    beta: float,
    steps: int,
    repeats: int,
    device: torch.device,
    seed: int = 0,
) -> list[dict[str, float]]:
    """Time retrieval for each memory-bank size and return one row per size."""

    torch.manual_seed(seed)
    return [
        _time_size(
            n,
            batch=batch,
            dim=dim,
            beta=beta,
            steps=steps,
            repeats=repeats,
            device=device,
        )
        for n in sizes
    ]


def format_table(rows: Sequence[dict[str, float]], *, steps: int) -> str:
    header = (
        f"| memories | bank (MB) | scores [B,N] (MB) | 1 update (ms) "
        f"| 1 update + diagnostics (ms) | {steps} updates (ms) |"
    )
    lines = [header, "|" + "---|" * 6]
    for r in rows:
        lines.append(
            f"| {int(r['num_memories'])} | {r['bank_mb']:.2f} "
            f"| {r['score_matrix_mb']:.2f} | {r['retrieve_ms']:.2f} "
            f"| {r['with_diagnostics_ms']:.2f} | {r['multi_step_ms']:.2f} |"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--sizes", type=int, nargs="+", default=[80, 1000, 10000, 100000]
    )
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--beta", type=float, default=10.0)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--quick", action="store_true", help="tiny sizes, 2 repeats")
    args = parser.parse_args(argv)

    sizes = [80, 500, 2000] if args.quick else args.sizes
    repeats = 2 if args.quick else args.repeats
    device = torch.device(args.device)

    rows = run(
        sizes,
        batch=args.batch,
        dim=args.dim,
        beta=args.beta,
        steps=args.steps,
        repeats=repeats,
        device=device,
    )
    print(
        f"batch={args.batch} dim={args.dim} beta={args.beta} "
        f"device={device} threads={torch.get_num_threads()}"
    )
    print(format_table(rows, steps=args.steps))


if __name__ == "__main__":
    main()
