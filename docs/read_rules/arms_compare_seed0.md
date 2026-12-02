Seeds [0], 20 epochs, 10000 official test images per condition. Pixel MSE is measured against the clean image (lower is better). Probe accuracy is a nearest-centroid probe on the decoder logits, fitted on clean training logits (higher is better). 'Nudge (read + input)' adds the retrieved logits to the input logits; 'nudge (50/50 blend)' averages them. Both nudge forms are interpretations of the mentor's description.


### Pixel MSE

| Method | Read | Clean | Gaussian 0.3 | Salt-pepper 0.15 | Occlusion 10x10 | Mean of noisy |
|---|---|---|---|---|---|---|
| Direct | none | 0.0052 | 0.0407 | 0.0320 | 0.0288 | 0.0338 |
| EMA | normal | 0.0738 | 0.0966 | 0.0939 | 0.0785 | 0.0897 |
| EMA | nudge (read + input) | 0.0353 | 0.0589 | 0.0554 | 0.0544 | 0.0562 |
| EMA | nudge (50/50 blend) | 0.0310 | 0.0524 | 0.0491 | 0.0492 | 0.0502 |
| Kalman | normal | 0.0831 | 0.1019 | 0.1019 | 0.0863 | 0.0967 |
| Kalman | nudge (read + input) | 0.0400 | 0.0653 | 0.0626 | 0.0561 | 0.0613 |
| Kalman | nudge (50/50 blend) | 0.0347 | 0.0578 | 0.0555 | 0.0504 | 0.0546 |
| Hybrid | normal | 0.0734 | 0.0962 | 0.0943 | 0.0772 | 0.0892 |
| Hybrid | nudge (read + input) | 0.0346 | 0.0578 | 0.0542 | 0.0528 | 0.0549 |
| Hybrid | nudge (50/50 blend) | 0.0302 | 0.0510 | 0.0477 | 0.0476 | 0.0488 |
| Momentum | normal | 0.0770 | 0.1049 | 0.1032 | 0.0789 | 0.0957 |
| Momentum | nudge (read + input) | 0.0347 | 0.0637 | 0.0589 | 0.0520 | 0.0582 |
| Momentum | nudge (50/50 blend) | 0.0300 | 0.0557 | 0.0517 | 0.0466 | 0.0513 |
| Dynamic | normal | 0.0777 | 0.1193 | 0.1139 | 0.0817 | 0.1050 |
| Dynamic | nudge (read + input) | 0.0363 | 0.0751 | 0.0670 | 0.0535 | 0.0652 |
| Dynamic | nudge (50/50 blend) | 0.0315 | 0.0665 | 0.0594 | 0.0481 | 0.0580 |
| GASS | normal | 0.0574 | 0.0598 | 0.0589 | 0.0596 | 0.0595 |
| GASS | nudge (read + input) | 0.0255 | 0.0358 | 0.0374 | 0.0447 | 0.0393 |
| GASS | nudge (50/50 blend) | 0.0219 | 0.0315 | 0.0325 | 0.0399 | 0.0347 |

### Probe accuracy

| Method | Read | Clean | Gaussian 0.3 | Salt-pepper 0.15 | Occlusion 10x10 | Mean of noisy |
|---|---|---|---|---|---|---|
| Direct | none | 76.2% | 30.3% | 34.4% | 68.4% | 44.4% |
| EMA | normal | 46.9% | 27.9% | 29.8% | 41.3% | 33.0% |
| EMA | nudge (read + input) | 49.2% | 28.9% | 31.0% | 44.5% | 34.8% |
| EMA | nudge (50/50 blend) | 55.4% | 27.2% | 31.6% | 46.9% | 35.2% |
| Kalman | normal | 39.9% | 18.8% | 19.1% | 36.4% | 24.8% |
| Kalman | nudge (read + input) | 43.6% | 19.3% | 20.1% | 39.2% | 26.2% |
| Kalman | nudge (50/50 blend) | 51.6% | 20.7% | 21.5% | 45.0% | 29.1% |
| Hybrid | normal | 49.0% | 20.3% | 23.6% | 44.7% | 29.6% |
| Hybrid | nudge (read + input) | 53.5% | 24.0% | 28.0% | 48.4% | 33.5% |
| Hybrid | nudge (50/50 blend) | 62.2% | 24.2% | 30.0% | 53.9% | 36.0% |
| Momentum | normal | 45.8% | 17.0% | 18.4% | 42.3% | 25.9% |
| Momentum | nudge (read + input) | 45.4% | 17.4% | 20.4% | 42.2% | 26.7% |
| Momentum | nudge (50/50 blend) | 57.6% | 24.2% | 25.5% | 51.4% | 33.7% |
| Dynamic | normal | 43.4% | 15.6% | 16.9% | 39.0% | 23.8% |
| Dynamic | nudge (read + input) | 45.1% | 15.8% | 17.8% | 40.8% | 24.8% |
| Dynamic | nudge (50/50 blend) | 58.4% | 21.0% | 24.7% | 50.7% | 32.1% |
| GASS | normal | 52.8% | 50.7% | 50.9% | 50.1% | 50.6% |
| GASS | nudge (read + input) | 68.6% | 65.4% | 66.0% | 62.4% | 64.6% |
| GASS | nudge (50/50 blend) | 72.8% | 47.3% | 51.7% | 66.0% | 55.0% |

### Images improved vs the unrefined decoder output

| Method | Read | Clean | Gaussian 0.3 | Salt-pepper 0.15 | Occlusion 10x10 | Mean of noisy |
|---|---|---|---|---|---|---|
| Direct | none | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| EMA | normal | 0.0% | 6.8% | 4.5% | 4.4% | 5.2% |
| EMA | nudge (read + input) | 0.0% | 25.6% | 13.5% | 1.3% | 13.5% |
| EMA | nudge (50/50 blend) | 0.0% | 32.4% | 20.2% | 4.3% | 19.0% |
| Kalman | normal | 0.0% | 2.3% | 1.0% | 3.3% | 2.2% |
| Kalman | nudge (read + input) | 0.0% | 12.4% | 4.7% | 1.7% | 6.2% |
| Kalman | nudge (50/50 blend) | 0.0% | 21.5% | 9.1% | 3.8% | 11.5% |
| Hybrid | normal | 0.0% | 3.5% | 2.7% | 4.7% | 3.6% |
| Hybrid | nudge (read + input) | 0.0% | 19.5% | 10.2% | 1.3% | 10.3% |
| Hybrid | nudge (50/50 blend) | 0.0% | 29.9% | 16.8% | 4.5% | 17.1% |
| Momentum | normal | 0.0% | 1.3% | 0.7% | 4.0% | 2.0% |
| Momentum | nudge (read + input) | 0.0% | 14.3% | 6.1% | 1.6% | 7.3% |
| Momentum | nudge (50/50 blend) | 0.0% | 23.6% | 11.5% | 4.3% | 13.1% |
| Dynamic | normal | 0.0% | 1.6% | 0.8% | 4.1% | 2.2% |
| Dynamic | nudge (read + input) | 0.0% | 6.1% | 3.7% | 1.2% | 3.7% |
| Dynamic | nudge (50/50 blend) | 0.0% | 9.7% | 6.7% | 4.3% | 6.9% |
| GASS | normal | 0.0% | 24.8% | 15.3% | 9.6% | 16.6% |
| GASS | nudge (read + input) | 0.0% | 65.5% | 38.6% | 2.7% | 35.6% |
| GASS | nudge (50/50 blend) | 0.0% | 77.5% | 52.1% | 8.9% | 46.2% |

### Images made worse vs the unrefined decoder output

| Method | Read | Clean | Gaussian 0.3 | Salt-pepper 0.15 | Occlusion 10x10 | Mean of noisy |
|---|---|---|---|---|---|---|
| Direct | none | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| EMA | normal | 100.0% | 93.3% | 95.6% | 95.6% | 94.8% |
| EMA | nudge (read + input) | 100.0% | 74.4% | 86.5% | 98.7% | 86.5% |
| EMA | nudge (50/50 blend) | 100.0% | 67.6% | 79.8% | 95.7% | 81.0% |
| Kalman | normal | 100.0% | 97.7% | 99.0% | 96.7% | 97.8% |
| Kalman | nudge (read + input) | 100.0% | 87.6% | 95.3% | 98.3% | 93.8% |
| Kalman | nudge (50/50 blend) | 100.0% | 78.5% | 90.9% | 96.2% | 88.5% |
| Hybrid | normal | 100.0% | 96.5% | 97.3% | 95.2% | 96.4% |
| Hybrid | nudge (read + input) | 100.0% | 80.5% | 89.8% | 98.7% | 89.7% |
| Hybrid | nudge (50/50 blend) | 100.0% | 70.1% | 83.2% | 95.6% | 82.9% |
| Momentum | normal | 100.0% | 98.7% | 99.3% | 96.0% | 98.0% |
| Momentum | nudge (read + input) | 100.0% | 85.7% | 93.9% | 98.4% | 92.7% |
| Momentum | nudge (50/50 blend) | 100.0% | 76.4% | 88.5% | 95.7% | 86.9% |
| Dynamic | normal | 100.0% | 98.4% | 99.2% | 95.9% | 97.8% |
| Dynamic | nudge (read + input) | 100.0% | 93.9% | 96.3% | 98.8% | 96.3% |
| Dynamic | nudge (50/50 blend) | 100.0% | 90.3% | 93.3% | 95.7% | 93.1% |
| GASS | normal | 100.0% | 75.2% | 84.8% | 90.4% | 83.4% |
| GASS | nudge (read + input) | 100.0% | 34.5% | 61.4% | 97.3% | 64.4% |
| GASS | nudge (50/50 blend) | 100.0% | 22.5% | 47.9% | 91.1% | 53.8% |
