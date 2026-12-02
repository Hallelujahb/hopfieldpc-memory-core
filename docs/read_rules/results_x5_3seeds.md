Mean ± std over 3 seeds (each seed: different memory sample, test images, noise, detector).
Lower is better for MSE and leak; higher is better for acc and recall. 'seen' = erasures the detector trained on (dropout 0.4, 3 patches, 10x10 block); 'held' = bar and disc erasures it never saw; 'noise' = mean MSE over gauss0.3, gauss0.4, sp0.15.

### Clean input and erasure damage (seen kinds)

| method | clean | seen_mse | seen_acc | seen_rec | seen_leak |
|---|---|---|---|---|---|
| identity | 0.0000 ± 0.0000 | 0.0257 ± 0.0000 | 0.833 ± 0.003 | 0.000 ± 0.000 | 0.0002 ± 0.0000 |
| robust local ridge (A+) | 0.0096 ± 0.0000 | 0.0189 ± 0.0001 | 0.877 ± 0.004 | 0.332 ± 0.005 | 0.0177 ± 0.0000 |
| plain read (beta 20, my reimplementation) | 0.0192 ± 0.0002 | 0.0261 ± 0.0001 | 0.822 ± 0.003 | 0.416 ± 0.006 | 0.0270 ± 0.0002 |
| nudge, literal q + read (my reading) | 0.0188 ± 0.0001 | 0.0209 ± 0.0001 | 0.873 ± 0.001 | 0.416 ± 0.006 | 0.0272 ± 0.0002 |
| nudge, 0.5 blend (my reading) | 0.0048 ± 0.0000 | 0.0192 ± 0.0000 | 0.861 ± 0.003 | 0.000 ± 0.000 | 0.0136 ± 0.0001 |
| hand-built EM detector + fill | 0.0017 ± 0.0000 | 0.0153 ± 0.0001 | 0.900 ± 0.002 | 0.316 ± 0.003 | 0.0107 ± 0.0000 |
| ORACLE geometric-mask ridge | - | 0.0047 ± 0.0000 | 0.935 ± 0.002 | 0.792 ± 0.002 | 0.0070 ± 0.0000 |
| detector-guided fill (no denoising) | 0.0001 ± 0.0000 | 0.0084 ± 0.0003 | 0.913 ± 0.004 | 0.499 ± 0.018 | 0.0055 ± 0.0003 |
| detector-guided fill + robust read | 0.0096 ± 0.0000 | 0.0158 ± 0.0001 | 0.902 ± 0.002 | 0.534 ± 0.013 | 0.0179 ± 0.0001 |

### Erasure shapes never seen by the detector

| method | held_mse | held_acc | held_rec | held_leak |
|---|---|---|---|---|
| identity | 0.0126 ± 0.0000 | 0.843 ± 0.004 | 0.000 ± 0.000 | 0.0002 ± 0.0000 |
| robust local ridge (A+) | 0.0150 ± 0.0001 | 0.894 ± 0.001 | 0.321 ± 0.007 | 0.0190 ± 0.0000 |
| plain read (beta 20, my reimplementation) | 0.0222 ± 0.0001 | 0.859 ± 0.007 | 0.479 ± 0.005 | 0.0273 ± 0.0003 |
| nudge, literal q + read (my reading) | 0.0200 ± 0.0001 | 0.889 ± 0.003 | 0.479 ± 0.005 | 0.0276 ± 0.0003 |
| nudge, 0.5 blend (my reading) | 0.0116 ± 0.0000 | 0.879 ± 0.005 | 0.000 ± 0.000 | 0.0138 ± 0.0001 |
| hand-built EM detector + fill | 0.0076 ± 0.0001 | 0.919 ± 0.002 | 0.427 ± 0.005 | 0.0101 ± 0.0000 |
| ORACLE geometric-mask ridge | 0.0031 ± 0.0000 | 0.937 ± 0.001 | 0.771 ± 0.000 | 0.0044 ± 0.0000 |
| detector-guided fill (no denoising) | 0.0061 ± 0.0003 | 0.914 ± 0.005 | 0.374 ± 0.033 | 0.0034 ± 0.0002 |
| detector-guided fill + robust read | 0.0138 ± 0.0002 | 0.910 ± 0.004 | 0.438 ± 0.022 | 0.0190 ± 0.0000 |

### Noise (no ink erased)

| method | noise_mse |
|---|---|
| identity | 0.0662 ± 0.0000 |
| robust local ridge (A+) | 0.0150 ± 0.0001 |
| plain read (beta 20, my reimplementation) | 0.0245 ± 0.0003 |
| nudge, literal q + read (my reading) | 0.0864 ± 0.0003 |
| nudge, 0.5 blend (my reading) | 0.0271 ± 0.0000 |
| hand-built EM detector + fill | 0.0270 ± 0.0000 |
| ORACLE geometric-mask ridge | - |
| detector-guided fill (no denoising) | 0.0661 ± 0.0000 |
| detector-guided fill + robust read | 0.0150 ± 0.0001 |

### Change versus `plain read (beta 20, my reimplementation)` (negative MSE/leak change = better; accuracy and recall in absolute points)

| method | clean MSE | erasure MSE | held-out shape MSE | noise MSE | erasure acc (pts) | erasure recall (pts) | leak |
|---|---|---|---|---|---|---|---|
| identity | -100% | -1% | -43% | +170% | +1 pts | -42 pts | -99% |
| robust local ridge (A+) | -50% | -28% | -33% | -39% | +5 pts | -8 pts | -35% |
| nudge, literal q + read (my reading) | -2% | -20% | -10% | +253% | +5 pts | +0 pts | +1% |
| nudge, 0.5 blend (my reading) | -75% | -26% | -48% | +11% | +4 pts | -42 pts | -50% |
| hand-built EM detector + fill | -91% | -41% | -66% | +10% | +8 pts | -10 pts | -60% |
| ORACLE geometric-mask ridge | - | -82% | -86% | - | +11 pts | +38 pts | -74% |
| detector-guided fill (no denoising) | -99% | -68% | -73% | +170% | +9 pts | +8 pts | -80% |
| detector-guided fill + robust read | -50% | -40% | -38% | -39% | +8 pts | +12 pts | -34% |

### Visible-stroke error, seed 0 (mean abs error on bright pixels the corruption did not touch; lower is better)
```
VISIBLE-STROKE error
                                   clean0  drop0.4 patches3   occl10 gauss0.3 gauss0.4   sp0.15     bar0    disc0
identity                           0.0000   0.0000   0.0000   0.0000   0.0274   0.0257   0.0009   0.0000   0.0000
robust local ridge (A+)              0.1377   0.2446   0.1544   0.1722   0.1512   0.1554   0.1363   0.1465   0.1618
plain read (beta 20, my reimplementation)        0.2190   0.3783   0.2438   0.2718   0.2514   0.2910   0.2632   0.2333   0.2555
nudge, literal q + read (my reading)     0.1063   0.0975   0.1055   0.1043   0.0642   0.0566   0.1030   0.1059   0.1049
nudge, 0.5 blend (my reading)             0.1095   0.1892   0.1219   0.1359   0.1257   0.1441   0.1312   0.1167   0.1277
hand-built EM detector + fill              0.0299   0.1113   0.0349   0.0329   0.0484   0.0548   0.0397   0.0332   0.0325
ORACLE geometric-mask ridge             -   0.0000   0.0000   0.0000        -        -        -   0.0000   0.0000
detector-guided fill (no denoising)                      0.0000   0.0000   0.0000   0.0000   0.0274   0.0257   0.0009   0.0000   0.0000
detector-guided fill + robust read              0.1377   0.2445   0.1544   0.1722   0.1512   0.1554   0.1363   0.1465   0.1618

```

## Appendix: raw SUMMARY blocks per seed (original row names)

### seed 0
```
SUMMARY  seen=['drop0.4', 'patches3', 'occl10'] held-out=['bar0', 'disc0'] noise=['gauss0.3', 'gauss0.4', 'sp0.15']
                                clean | seen: mse    acc   rec5   leak | held: mse    acc   rec5   leak | noise_mse
identity                          0.0000 |   0.0258   0.8280   0.0000   0.0002 |   0.0126   0.8480   0.0000   0.0002 |   0.0662
robust local ridge (A+)             0.0097 |   0.0190   0.8737   0.3305   0.0177 |   0.0149   0.8932   0.3251   0.0190 |   0.0151
plain read (beta 20, my reimplementation)       0.0194 |   0.0262   0.8220   0.4154   0.0273 |   0.0223   0.8640   0.4811   0.0275 |   0.0247
nudge, literal q + read (my reading)    0.0189 |   0.0210   0.8720   0.4154   0.0275 |   0.0200   0.8927   0.4811   0.0278 |   0.0865
nudge, 0.5 blend (my reading)            0.0049 |   0.0192   0.8563   0.0000   0.0137 |   0.0116   0.8833   0.0000   0.0139 |   0.0271
hand-built EM detector + fill             0.0017 |   0.0154   0.8972   0.3139   0.0107 |   0.0075   0.9162   0.4331   0.0101 |   0.0270
ORACLE geometric-mask ridge           - |   0.0047   0.9365   0.7906   0.0070 |   0.0031   0.9363   0.7707   0.0044 |       -
detector-guided fill (no denoising)                     0.0001 |   0.0080   0.9157   0.5248   0.0059 |   0.0056   0.9163   0.4207   0.0036 |   0.0661
detector-guided fill + robust read             0.0096 |   0.0156   0.9035   0.5516   0.0180 |   0.0136   0.9128   0.4686   0.0191 |   0.0151
```

### seed 1
```
SUMMARY  seen=['drop0.4', 'patches3', 'occl10'] held-out=['bar0', 'disc0'] noise=['gauss0.3', 'gauss0.4', 'sp0.15']
                                clean | seen: mse    acc   rec5   leak | held: mse    acc   rec5   leak | noise_mse
identity                          0.0000 |   0.0257   0.8360   0.0000   0.0002 |   0.0126   0.8403   0.0000   0.0002 |   0.0661
robust local ridge (A+)             0.0096 |   0.0187   0.8818   0.3378   0.0176 |   0.0149   0.8957   0.3269   0.0191 |   0.0150
plain read (beta 20, my reimplementation)       0.0193 |   0.0261   0.8177   0.4239   0.0270 |   0.0222   0.8495   0.4836   0.0275 |   0.0246
nudge, literal q + read (my reading)    0.0189 |   0.0208   0.8722   0.4239   0.0272 |   0.0201   0.8855   0.4836   0.0278 |   0.0868
nudge, 0.5 blend (my reading)            0.0048 |   0.0191   0.8618   0.0000   0.0136 |   0.0116   0.8720   0.0000   0.0139 |   0.0271
hand-built EM detector + fill             0.0017 |   0.0152   0.9032   0.3207   0.0107 |   0.0075   0.9185   0.4282   0.0101 |   0.0270
ORACLE geometric-mask ridge           - |   0.0046   0.9347   0.7944   0.0070 |   0.0031   0.9380   0.7708   0.0043 |       -
detector-guided fill (no denoising)                     0.0001 |   0.0085   0.9157   0.4865   0.0054 |   0.0062   0.9173   0.3520   0.0032 |   0.0661
detector-guided fill + robust read             0.0096 |   0.0158   0.9038   0.5259   0.0178 |   0.0138   0.9112   0.4248   0.0190 |   0.0150
```

### seed 2
```
SUMMARY  seen=['drop0.4', 'patches3', 'occl10'] held-out=['bar0', 'disc0'] noise=['gauss0.3', 'gauss0.4', 'sp0.15']
                                clean | seen: mse    acc   rec5   leak | held: mse    acc   rec5   leak | noise_mse
identity                          0.0000 |   0.0257   0.8337   0.0000   0.0002 |   0.0127   0.8405   0.0000   0.0002 |   0.0662
robust local ridge (A+)             0.0096 |   0.0189   0.8747   0.3265   0.0177 |   0.0151   0.8925   0.3121   0.0190 |   0.0149
plain read (beta 20, my reimplementation)       0.0190 |   0.0259   0.8262   0.4091   0.0267 |   0.0221   0.8625   0.4716   0.0269 |   0.0241
nudge, literal q + read (my reading)    0.0186 |   0.0208   0.8750   0.4091   0.0269 |   0.0199   0.8882   0.4716   0.0271 |   0.0860
nudge, 0.5 blend (my reading)            0.0048 |   0.0192   0.8647   0.0000   0.0135 |   0.0117   0.8810   0.0000   0.0136 |   0.0270
hand-built EM detector + fill             0.0017 |   0.0153   0.9003   0.3135   0.0106 |   0.0077   0.9210   0.4211   0.0100 |   0.0269
ORACLE geometric-mask ridge           - |   0.0047   0.9325   0.7901   0.0070 |   0.0032   0.9372   0.7709   0.0044 |       -
detector-guided fill (no denoising)                     0.0001 |   0.0086   0.9065   0.4853   0.0053 |   0.0064   0.9070   0.3480   0.0033 |   0.0661
detector-guided fill + robust read             0.0096 |   0.0159   0.8997   0.5234   0.0178 |   0.0140   0.9047   0.4203   0.0190 |   0.0149
```
