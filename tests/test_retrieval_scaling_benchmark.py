"""Smoke tests for benchmarks.retrieval_scaling (tiny sizes, no timing assertions)."""

from __future__ import annotations

import math

import torch

from benchmarks.retrieval_scaling import format_table, main, run


def test_run_returns_one_finite_row_per_size() -> None:
    rows = run(
        [4, 16],
        batch=3,
        dim=8,
        beta=2.0,
        steps=2,
        repeats=1,
        device=torch.device("cpu"),
    )
    assert [r["num_memories"] for r in rows] == [4, 16]
    for r in rows:
        assert all(math.isfinite(v) and v >= 0 for v in r.values())
    assert rows[1]["bank_mb"] == 4 * rows[0]["bank_mb"]
    assert rows[1]["score_matrix_mb"] == 4 * rows[0]["score_matrix_mb"]


def test_format_table_has_header_and_rows() -> None:
    rows = run(
        [4], batch=2, dim=4, beta=1.0, steps=2, repeats=1, device=torch.device("cpu")
    )
    lines = format_table(rows, steps=2).splitlines()
    assert len(lines) == 3 and lines[0].startswith("| memories")
    assert "2 updates" in lines[0]


def test_main_quick_prints_table(capsys) -> None:
    main(["--quick", "--dim", "8", "--batch", "2"])
    out = capsys.readouterr().out
    assert "| memories" in out and "device=cpu" in out
