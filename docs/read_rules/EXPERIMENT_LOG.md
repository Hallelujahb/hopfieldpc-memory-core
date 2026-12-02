# Experiment log: read rules for missing strokes (25 Nov to 1 Dec 2026)

Task (mentor, 25 Nov): find a read rule that works for clean and noisy input and recovers missing strokes while preserving visible parts, on MNIST (CIFAR-10 optional).

## 1. Autoencoder-latent reads (read_rules_ae.py)
- Conv autoencoder, 64-d latent, 20 epochs, 8 class prototypes. 3 seeds, Gaussian 0.3, noisy MSE: direct decode 0.0370, plain latent read 0.0451 (22% worse), latent nudge 0.0278 (25% better), novelty-gated 0.0293 (21% better). Accuracy at Gaussian 0.3 did not improve.
- Negative: a denoising autoencoder trained on corrupted inputs with no memory beats all latent reads (Gaussian 0.3 MSE 0.0062 vs 0.0300 for the clean-trained autoencoder). The earlier gain held only against a clean-trained autoencoder.
- Coverage-gated pixel fill: clean MSE 0.0013, visible-stroke error under 0.03, but worse than the autoencoder on dropout, Gaussian and salt-and-pepper.

## 2. CIFAR-10 embedding reads (cifar_embedding_read.py)
- Reconstruction-autoencoder reads all lost to the autoencoder alone. Embedding protocol, 3 seeds, noise-augmented: baseline clean 0.789 / noisy 0.665; plain read 0.794 / 0.669; logit fusion 0.801 / 0.676 (about +1.1 points, best in every seed). Robustness comes from noise-augmented training; the read adds about one point. Not pursued further.

## 3. Pixel-space exemplar reads, no autoencoder in the read path (read_lab_x1.py)
- Robust local ridge vs plain read: clean MSE 0.0194 to 0.0097, noisy MSE 0.0255 to 0.0170. With a novelty gate calibrated on clean validation: clean MSE 0.0011.
- Versus a denoising autoencoder trained only on Gaussian and salt-and-pepper: the autoencoder wins on those; on dropout, patches and occlusion it never saw, memory has lower MSE (dropout 0.0207 vs 0.0375). Tuning only on Gaussian and salt-and-pepper gave identical memory rows.

## 4. Gappy read and evidence fill (read_lab_x2.py)
- 3 seeds: evidence fill cut erasure MSE to 0.0157 (robust ridge 0.0189) with clean MSE 0.0024, but recall only about 0.24.
- A 5x larger memory (shifted copies) barely helped: more memory is not the lever for recall.
- Strict check (tuned only on Gaussian and salt-and-pepper): the evidence fill collapsed to recall 0.04 and erasure MSE 0.0228. Negative result: not recommended.
- Dilating the distrusted region was tuned to zero: no effect.

## 5. Oracle diagnostic (read_lab_x3.py)
- Given the true erased-pixel mask, a local ridge on trusted pixels reaches recall 0.79 / 0.67 / 0.61 (dropout / patches / block) vs blind robust ridge 0.48 / 0.33 / 0.18. Memory and fit are not the limit; detecting the damage is.
- Recall at 0.3 is much higher than at 0.5 (0.94 / 0.87 / 0.83), so filled pixels are partly gray. The oracle there knew the erased pixels, so it is optimistic.

## 6. Hand-built EM damage detector (read_lab_x4.py)
- Detector from pooled "model sees ink, query is dark" evidence. Erasure MSE 0.0153 (robust ridge 0.0189), leak down to 0.0107, recall no better than the robust ridge (0.32). Geometric-mask oracle: 0.0047, recall 0.79. Sharpening filled pixels raised recall slightly but worsened MSE.

## 7. Learned damage detector (read_lab_x5.py)
- Conv net on `[query, fit, fit - query]`, trained on 30000 images disjoint from the memory. 3-seed result: erasure MSE 0.0084 (fill only), recall 0.50, clean MSE 0.0001. See README for the full table and limits.

## What did not work
- More memory or shifted exemplars for recall; dilating the distrusted region; evidence fill under strict tuning; sharpening of filled pixels; latent reads against a denoising autoencoder; CIFAR reconstruction reads.

## Open items
- Obtain the exact nudge formula and compare against the Experiment 5/6 pipeline.
- Close the recall gap to the oracle (0.50 vs 0.79), especially on unseen erasure shapes.
- Combine with a denoising autoencoder for Gaussian and salt-and-pepper noise.
- Real (non-synthetic) damage; datasets beyond MNIST.
