# Reproducibility check (Phase 6)

Re-evaluate: saved checkpoint + saved config + committed test manifest must give IDENTICAL metrics.
Retrain: same seed retrained from the saved config; small differences are expected on TPU/GPU.

| experiment | run | check | saved AUROC | new AUROC | saved acc | new acc | max abs diff | CM equal | reproduced |
|---|---|---|---|---|---|---|---|---|---|
| augment_combined | 20261203-061921_s0_eric_chen | re-evaluate | 0.988379 | 0.988379 | 0.944667 | 0.944667 | 0.00e+00 | yes | YES |
| augment_combined_harmonized | 20261203-073242_s0_eric_chen | re-evaluate | 0.980984 | 0.980984 | 0.928222 | 0.928222 | 0.00e+00 | yes | YES |
| augment_faceswap | 20261203-011907_s0_eric_chen | re-evaluate | 0.983843 | 0.983843 | 0.928889 | 0.928889 | 0.00e+00 | yes | YES |
| augment_faceswap_harmonized | 20261203-023342_s0_eric_chen | re-evaluate | 0.970341 | 0.970341 | 0.899111 | 0.899111 | 0.00e+00 | yes | YES |
| augment_text2img | 20261203-035309_s0_eric_chen | re-evaluate | 0.999913 | 0.999913 | 0.996333 | 0.996333 | 0.00e+00 | yes | YES |
| augment_text2img_harmonized | 20261203-050610_s0_eric_chen | re-evaluate | 0.999849 | 0.999849 | 0.995111 | 0.995111 | 0.00e+00 | yes | YES |
| baseline_combined | 20261201-195652_s0_eric_chen | re-evaluate | 0.989885 | 0.989885 | 0.947889 | 0.947889 | 0.00e+00 | yes | YES |
| baseline_combined_harmonized | 20261201-221607_s0_eric_chen | re-evaluate | 0.981320 | 0.981320 | 0.926444 | 0.926444 | 0.00e+00 | yes | YES |
| baseline_faceswap | 20261129-231029_s0_eric_chen | re-evaluate | 0.985923 | 0.985923 | 0.936444 | 0.936444 | 0.00e+00 | yes | YES |
| baseline_faceswap_harmonized | 20261130-002411_s0_eric_chen | re-evaluate | 0.969620 | 0.969620 | 0.899556 | 0.899556 | 0.00e+00 | yes | YES |
| baseline_text2img | 20261130-014201_s0_eric_chen | re-evaluate | 0.999711 | 0.999711 | 0.996667 | 0.996667 | 0.00e+00 | yes | YES |
| baseline_text2img_harmonized | 20261201-185910_s0_eric_chen | re-evaluate | 0.999903 | 0.999903 | 0.996111 | 0.996111 | 0.00e+00 | yes | YES |
| baseline_faceswap | 20261129-231029_s0_eric_chen | retrain -> 20261204-000731_s0_eric_chen | 0.985923 | 0.985923 | 0.936444 | 0.936444 | 0.00e+00 | yes | YES |

**13/13 checks reproduced.**
