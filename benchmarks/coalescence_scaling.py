"""Compare dense masked gram + persistence against the active-slot version.

Usage: python -m benchmarks.coalescence_scaling
"""

import statistics
import time

import torch

from hopfieldpc.functional import masked_gram_matrix
from hopfieldpc.sparse_pairs import SparsePairCounter, active_gram_matrix, advance_and_rank


def med(fn, reps=5):
    fn()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts) * 1e3


def main():
    torch.set_num_threads(1)
    d, active = 64, 12
    print(f"torch {torch.__version__}, 1 thread, D={d}, active={active}")
    print(f"{'n':>6} {'dense ms':>9} {'active ms':>10} {'rank ms':>8} {'dense MB':>9} {'sparse KB':>10}")
    for n in (800, 4000, 8000, 16000):
        values = torch.randn(n, d)
        center = values.mean(0)
        mask = torch.zeros(n, dtype=torch.bool)
        mask[:active] = True
        dense_ms = med(lambda: masked_gram_matrix(values, center, mask), reps=3) if n <= 8000 else float("nan")
        act_ms = med(lambda: active_gram_matrix(values, center, mask))
        idx, gram = active_gram_matrix(values, center, mask)
        counter = SparsePairCounter()
        rank_ms = med(lambda: advance_and_rank(idx, gram, 0.0, counter, 2, n))
        print(
            f"{n:>6} {dense_ms:>9.1f} {act_ms:>10.3f} {rank_ms:>8.3f} "
            f"{n * n * 8 / 1e6:>9.1f} {counter.nbytes() / 1e3:>10.2f}"
        )


if __name__ == "__main__":
    main()
