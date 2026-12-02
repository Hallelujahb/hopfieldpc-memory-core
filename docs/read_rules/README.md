# Read rules that preserve clean input and visible strokes

## Problem
The plain read computes similarity to each stored vector, scales by beta, applies softmax and returns the weighted sum of the vectors. This changes clean input substantially, does not preserve visible strokes and does not recover erased strokes. A nudge (similarity-weighted vector plus the query) keeps visible parts but does not recover missing parts.

Task: find a read rule that (1) leaves clean input alone, (2) keeps visible strokes, (3) recovers missing strokes, on MNIST.

## What is in this change
- Library (opt-in, defaults unchanged, with tests): optional arguments on the existing retrieval functions (`key_query`/`key_memory` for separate key and value scoring, a novelty gate on `multi_step_retrieve`) and new functions `calibrate_novelty_gate`, `fill_read`, `calibrate_coverage_gate`, `prototype_class_mass`, `fusion_read`, `robust_ridge_read` (the robust local ridge read, the "robust local ridge (A+)" rows below; it does not gate by itself) in `src/hopfieldpc/functional.py`.
- Benchmarks:
  - `read_rules_ae.py`, `cifar_embedding_read.py`: autoencoder-latent and embedding read rules (MNIST, CIFAR-10).
  - `read_lab_x1.py`: pixel-space exemplar reads with no autoencoder in the read path (robust local ridge, trust restore, novelty gate, denoising-AE baselines).
  - `read_lab_x2.py`: gappy read and evidence fill, 3 seeds, strict held-out tuning check.
  - `read_lab_x3.py`: oracle diagnostic (true damage mask given) to locate the bottleneck.
  - `read_lab_x4.py`: hand-built EM damage detector and a geometric-mask oracle.
  - `read_lab_x5.py`: learned damage detector, held-out erasure shapes, nudge rows. Source of the final results.
  - `summarize_read_runs.py`: mean and std over seeds.
- Docs: this file, `EXPERIMENT_LOG.md` (history and negative results), `results_x5_3seeds.md` (full tables with std and raw per-seed blocks).

## Method (best variants)
1. Fit the query in the span of its nearest stored exemplars with a local ridge regression.
2. A small conv net takes `[query, fit, fit - query]` and predicts which pixels are erased. It is trained on images disjoint from the memory, with clean and noisy inputs (empty mask) and dropout, erased patches and erased boxes.
3. Refit using only trusted pixels (mask-aware neighbour search), then fill only the pixels flagged as damaged. Every other pixel is returned as observed. This is "detector-guided fill (no denoising)": it leaves clean input untouched and does not touch noise.
4. "Detector-guided fill + robust read": outside the damaged region a robust (Cauchy-weighted) local ridge read also removes Gaussian and salt-and-pepper noise.

## Final results (mean of 3 seeds)
MNIST pixel space, 6000 unlabeled exemplars, 2000 test images per seed. Each seed changes the memory sample, test images, corruption noise and detector training data. Erased pixels are set to 0. Erasure = mean over dropout 0.4, three 5x5 erased patches and one 10x10 erased block. Recall = fraction of erased stroke pixels brought back above 0.5. Leak = mean output on pixels dark in both clean and corrupted image (invented ink). Std over seeds is in `results_x5_3seeds.md` (MSE std 0.0001 to 0.0003, recall std 0.005 to 0.03).

| method | clean MSE | erasure MSE | erasure acc | recall | leak | noise MSE |
|---|---|---|---|---|---|---|
| identity (no read) | 0.0000 | 0.0257 | 0.833 | 0.000 | 0.0002 | 0.0662 |
| plain read (beta 20, my reimplementation) | 0.0192 | 0.0261 | 0.822 | 0.416 | 0.0270 | 0.0245 |
| nudge, literal q + read (my reading) | 0.0188 | 0.0209 | 0.873 | 0.416 | 0.0272 | 0.0864 |
| nudge, 0.5 blend (my reading) | 0.0048 | 0.0192 | 0.861 | 0.000 | 0.0136 | 0.0271 |
| robust local ridge (A+) | 0.0096 | 0.0189 | 0.877 | 0.332 | 0.0177 | 0.0150 |
| hand-built EM detector + fill | 0.0017 | 0.0153 | 0.900 | 0.316 | 0.0107 | 0.0270 |
| detector-guided fill (no denoising) | 0.0001 | 0.0084 | 0.913 | 0.499 | 0.0055 | 0.0661 |
| detector-guided fill + robust read | 0.0096 | 0.0158 | 0.902 | 0.534 | 0.0179 | 0.0150 |
| oracle (true damage geometry given) | n/a | 0.0047 | 0.935 | 0.792 | 0.0070 | n/a |

Erasure shapes the detector never saw in training (3x12 bar, radius-4 disc):

| method | MSE | acc | recall | leak |
|---|---|---|---|---|
| identity | 0.0126 | 0.843 | 0.000 | 0.0002 |
| plain read | 0.0222 | 0.859 | 0.479 | 0.0273 |
| nudge, literal | 0.0200 | 0.889 | 0.479 | 0.0276 |
| nudge, 0.5 blend | 0.0116 | 0.879 | 0.000 | 0.0138 |
| robust local ridge (A+) | 0.0150 | 0.894 | 0.321 | 0.0190 |
| hand-built EM detector + fill | 0.0076 | 0.919 | 0.427 | 0.0101 |
| detector-guided fill (no denoising) | 0.0061 | 0.914 | 0.374 | 0.0034 |
| detector-guided fill + robust read | 0.0138 | 0.910 | 0.438 | 0.0190 |
| oracle | 0.0031 | 0.937 | 0.771 | 0.0044 |

Against the plain read: clean MSE 0.0192 to 0.0001 (fill only); erasure MSE 68% lower (fill only) or 40% lower (with robust read); recall +8 or +12 points; leaked ink 80% or 34% lower; noise MSE 39% lower with the robust read.

## Limits (read before quoting any number)
- The plain read and both nudge rows are my pixel-space reimplementations over unlabeled exemplars, not the Experiment 5/6 autoencoder pipeline. The exact nudge formula is not on any pushed branch; the two variants are interpretations. The literal one cannot recover missing parts and amplifies noise (0.0864 vs 0.0662 for doing nothing); the 0.5 blend recovers nothing.
- About half of erased strokes are recovered (recall 0.50 to 0.53); the oracle reaches 0.79. Large erased blocks cannot be fully recovered from the image alone: even with a perfect mask the 10x10 block recall is about 0.61.
- On erasure shapes the detector never saw, MSE and leak stay far below the plain read but recall is lower (0.37 to 0.44 vs 0.48): cleaner, but fewer strokes brought back.
- The detector fill alone does not remove Gaussian or salt-and-pepper noise. The "+ robust read" variant does, at a cost in clean MSE (0.0096) and erasure MSE.
- A denoising autoencoder trained on Gaussian and salt-and-pepper noise beats every memory read on those noise types (noise MSE 0.0073 vs 0.0150 in the 3-seed x2 run). The memory reads win on damage such an autoencoder never saw.
- Hyperparameters (detector threshold and sharpness) were tuned on validation images that include erasures at other severities than the test. The detector trained on dropout, patches and boxes, so the "seen" numbers are in-distribution for it; the held-out table is the generalization test.
- The detector is a learned component (about 4 minutes of CPU training) and lives in the benchmark code, not the library API.
- The earlier evidence-fill read (x2) failed the strict check (tuned on noise only): erasure recall 0.04. Not recommended.
- MNIST only. The CIFAR-10 route gave a small gain (about +1 point from logit fusion over a noise-augmented baseline).
- Seeds vary data and detector training; the classifier used for accuracy has a fixed seed.

## Related work on the author's fork (not part of this change)
- `feat/pc-hopfield-coupling-readout`: PC + Hopfield coupling, heteroassociative readout (`hopfield_readout`, `class_prototypes`) and a pre-registered noise-trained-baseline experiment. Its recorded result: the Hopfield pull does not beat a baseline trained on noisy inputs at any noise level; noise training alone gains about 0.6 to 0.75 points. This is consistent with the denoising-AE finding above (different task: mini-PC classification accuracy).
- `feat/energy-consistent-coupling`: energy-consistent coupling, multi-bank curvature bound, diagnostics.
- `fix/repo-correctness`, `fix/normalize-energy-consistency`: small correctness fixes.
- `perf/*`: retrieval and active-slot performance work.
- Known overlaps: `readout.py` (`hopfield_readout`, `class_prototypes`) covers ground similar to `fusion_read` and `prototype_class_mass`; the perf active-slot work and Experiment 6 both rewrite the same code in `global_dynamic.py`, and the retrieval refactor in `perf/retrieval-redundant-passes` would need the key scoring ported into its prepared-memory structure.

## Reproduce
```bash
# from the repo root, with a venv that has torch and torchvision
python -u -m benchmarks.read_lab_x5 --seed 0 > x5_s0.log 2>&1   # repeat for seeds 1 and 2
python benchmarks/summarize_read_runs.py x5_s0.log x5_s1.log x5_s2.log
```
Other scripts take `--quick` for a smoke test. Logs are not committed.
