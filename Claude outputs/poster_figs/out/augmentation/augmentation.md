# Augmentation training (Phase 4)

Each model on its own task's test split; corrupted = mean over the 30 corrupted conditions
(6 corruptions × 5 severities; training only saw mild-moderate strengths, ≈ levels 1-3).
Values are means over seeds. Δ = augmented − baseline (same task and preprocessing).

## AUROC

| task | preprocessing | clean base | clean aug | Δ clean | corrupted base | corrupted aug | Δ corrupted | worst base | worst aug |
|---|---|---|---|---|---|---|---|---|---|
| faceswap | plain | 0.9863 | 0.9844 | -0.0019 | 0.9205 | 0.9434 | +0.0229 | 0.6415 | 0.6828 |
| faceswap | harmonized | 0.9702 | 0.9710 | +0.0008 | 0.9019 | 0.9248 | +0.0229 | 0.6309 | 0.6935 |
| text2img | plain | 0.9998 | 0.9999 | +0.0001 | 0.9896 | 0.9980 | +0.0084 | 0.8603 | 0.9769 |
| text2img | harmonized | 0.9998 | 0.9998 | -0.0000 | 0.9910 | 0.9980 | +0.0070 | 0.8626 | 0.9742 |
| combined | plain | 0.9900 | 0.9886 | -0.0014 | 0.9292 | 0.9491 | +0.0199 | 0.5057 | 0.5688 |
| combined | harmonized | 0.9809 | 0.9803 | -0.0006 | 0.9117 | 0.9403 | +0.0286 | 0.5402 | 0.6540 |

### AUROC: per-corruption mean (base → aug)

| task | preprocessing | jpeg | downscale | center_crop | gaussian_blur | brightness | gaussian_noise |
|---|---|---|---|---|---|---|---|
| faceswap | plain | 0.919 → 0.945 | 0.936 → 0.950 | 0.955 → 0.967 | 0.900 → 0.924 | 0.948 → 0.969 | 0.866 → 0.905 |
| faceswap | harmonized | 0.940 → 0.944 | 0.889 → 0.913 | 0.950 → 0.952 | 0.819 → 0.879 | 0.935 → 0.957 | 0.880 → 0.904 |
| text2img | plain | 0.996 → 1.000 | 0.989 → 0.998 | 0.997 → 0.999 | 0.988 → 0.998 | 0.997 → 0.999 | 0.970 → 0.995 |
| text2img | harmonized | 0.997 → 0.999 | 0.995 → 0.999 | 0.997 → 0.999 | 0.990 → 0.998 | 0.997 → 0.998 | 0.971 → 0.994 |
| combined | plain | 0.929 → 0.958 | 0.944 → 0.955 | 0.967 → 0.977 | 0.926 → 0.938 | 0.960 → 0.976 | 0.849 → 0.892 |
| combined | harmonized | 0.937 → 0.952 | 0.901 → 0.939 | 0.965 → 0.970 | 0.866 → 0.910 | 0.945 → 0.965 | 0.856 → 0.905 |

## Accuracy @0.5

| task | preprocessing | clean base | clean aug | Δ clean | corrupted base | corrupted aug | Δ corrupted | worst base | worst aug |
|---|---|---|---|---|---|---|---|---|---|
| faceswap | plain | 0.9372 | 0.9304 | -0.0069 | 0.8175 | 0.8673 | +0.0499 | 0.5798 | 0.5899 |
| faceswap | harmonized | 0.8989 | 0.9005 | +0.0016 | 0.8137 | 0.8455 | +0.0318 | 0.5656 | 0.6143 |
| text2img | plain | 0.9967 | 0.9961 | -0.0006 | 0.9021 | 0.9628 | +0.0607 | 0.5159 | 0.7177 |
| text2img | harmonized | 0.9955 | 0.9960 | +0.0005 | 0.9036 | 0.9659 | +0.0623 | 0.5204 | 0.6950 |
| combined | plain | 0.9476 | 0.9434 | -0.0043 | 0.8325 | 0.8845 | +0.0521 | 0.5193 | 0.5441 |
| combined | harmonized | 0.9275 | 0.9290 | +0.0015 | 0.8379 | 0.8763 | +0.0384 | 0.5310 | 0.5826 |

### Accuracy @0.5: per-corruption mean (base → aug)

| task | preprocessing | jpeg | downscale | center_crop | gaussian_blur | brightness | gaussian_noise |
|---|---|---|---|---|---|---|---|
| faceswap | plain | 0.826 → 0.852 | 0.824 → 0.880 | 0.884 → 0.899 | 0.811 → 0.850 | 0.809 → 0.896 | 0.750 → 0.828 |
| faceswap | harmonized | 0.859 → 0.866 | 0.792 → 0.832 | 0.871 → 0.876 | 0.719 → 0.796 | 0.841 → 0.878 | 0.799 → 0.825 |
| text2img | plain | 0.943 → 0.972 | 0.893 → 0.957 | 0.976 → 0.984 | 0.857 → 0.959 | 0.935 → 0.969 | 0.809 → 0.935 |
| text2img | harmonized | 0.925 → 0.969 | 0.897 → 0.975 | 0.978 → 0.985 | 0.864 → 0.971 | 0.936 → 0.967 | 0.822 → 0.929 |
| combined | plain | 0.840 → 0.872 | 0.841 → 0.891 | 0.902 → 0.921 | 0.833 → 0.872 | 0.839 → 0.912 | 0.741 → 0.839 |
| combined | harmonized | 0.867 → 0.885 | 0.828 → 0.874 | 0.907 → 0.917 | 0.769 → 0.843 | 0.867 → 0.899 | 0.789 → 0.841 |
