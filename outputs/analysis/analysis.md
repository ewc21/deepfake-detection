# Error analysis (Phase 5)

Threshold 0.5. FPR = real images called fake / real images; FNR = fakes called real / fakes.
Clean results use each model's own task test split (4,500 real + 4,500 fake images).

## Clean errors by fake type (mean over seeds)

| model | fpr | fnr_insight | fnr_text2img |
|---|---|---|---|
| faceswap plain | 0.067 | 0.059 | – |
| faceswap harmonized | 0.087 | 0.115 | – |
| faceswap plain + aug | 0.069 | 0.070 | – |
| faceswap harmonized + aug | 0.086 | 0.113 | – |
| text2img plain | 0.003 | – | 0.004 |
| text2img harmonized | 0.004 | – | 0.005 |
| text2img plain + aug | 0.004 | – | 0.004 |
| text2img harmonized + aug | 0.004 | – | 0.004 |
| combined plain | 0.049 | 0.105 | 0.007 |
| combined harmonized | 0.050 | 0.182 | 0.007 |
| combined plain + aug | 0.049 | 0.122 | 0.006 |
| combined harmonized + aug | 0.044 | 0.186 | 0.009 |

## Seed agreement: are mistakes systematic?

Images wrong in at least one seed vs. wrong in all seeds (consistent = hard for the model, not seed noise).

| model | wrong_in_any_seed | wrong_in_all_seeds | share_consistent |
|---|---|---|---|
| faceswap plain | 850 | 319 | 0.38 |
| faceswap harmonized | 1306 | 551 | 0.42 |
| faceswap plain + aug | 940 | 356 | 0.38 |
| faceswap harmonized + aug | 1305 | 512 | 0.39 |
| text2img plain | 54 | 14 | 0.26 |
| text2img harmonized | 80 | 12 | 0.15 |
| text2img plain + aug | 66 | 14 | 0.21 |
| text2img harmonized + aug | 72 | 11 | 0.15 |
| combined plain | 728 | 251 | 0.34 |
| combined harmonized | 978 | 373 | 0.38 |
| combined plain + aug | 802 | 258 | 0.32 |
| combined harmonized + aug | 955 | 379 | 0.40 |

## False-positive rate on REAL images by image property (baseline models)

Mean over seeds; n = real test images in the group. Overall FPR in the last column.

### file format

| model | JPEG (n=4343) | PNG (n=154) | GIF (n=3) | overall |
|---|---|---|---|---|
| faceswap plain | 0.067 | 0.076 | 0.000 | 0.067 |
| faceswap harmonized | 0.087 | 0.102 | 0.000 | 0.087 |
| text2img plain | 0.003 | 0.006 | 0.000 | 0.003 |
| text2img harmonized | 0.004 | 0.004 | 0.000 | 0.004 |
| combined plain | 0.047 | 0.084 | 0.000 | 0.049 |
| combined harmonized | 0.050 | 0.078 | 0.000 | 0.050 |

### grayscale

| model | colour (n=3888) | grayscale (n=612) | overall |
|---|---|---|---|
| faceswap plain | 0.068 | 0.063 | 0.067 |
| faceswap harmonized | 0.090 | 0.068 | 0.087 |
| text2img plain | 0.003 | 0.001 | 0.003 |
| text2img harmonized | 0.004 | 0.002 | 0.004 |
| combined plain | 0.048 | 0.052 | 0.049 |
| combined harmonized | 0.051 | 0.048 | 0.050 |

### size

| model | < 150 px (n=34) | 150-299 px (n=755) | 300-449 px (n=3347) | >= 450 px (n=364) | overall |
|---|---|---|---|---|---|
| faceswap plain | 0.020 | 0.092 | 0.063 | 0.052 | 0.067 |
| faceswap harmonized | 0.137 | 0.094 | 0.083 | 0.101 | 0.087 |
| text2img plain | 0.000 | 0.003 | 0.003 | 0.004 | 0.003 |
| text2img harmonized | 0.000 | 0.004 | 0.004 | 0.005 | 0.004 |
| combined plain | 0.029 | 0.058 | 0.047 | 0.047 | 0.049 |
| combined harmonized | 0.049 | 0.058 | 0.047 | 0.063 | 0.050 |

### aspect

| model | portrait (n=3118) | square-ish (n=504) | landscape (n=878) | overall |
|---|---|---|---|---|
| faceswap plain | 0.058 | 0.085 | 0.089 | 0.067 |
| faceswap harmonized | 0.075 | 0.095 | 0.127 | 0.087 |
| text2img plain | 0.001 | 0.015 | 0.004 | 0.003 |
| text2img harmonized | 0.001 | 0.019 | 0.005 | 0.004 |
| combined plain | 0.043 | 0.074 | 0.055 | 0.049 |
| combined harmonized | 0.043 | 0.075 | 0.064 | 0.050 |

### photo year

| model | before 1970 (n=547) | 1970-1999 (n=389) | 2000-2009 (n=1206) | 2010 or later (n=2358) | overall |
|---|---|---|---|---|---|
| faceswap plain | 0.057 | 0.105 | 0.083 | 0.055 | 0.067 |
| faceswap harmonized | 0.069 | 0.090 | 0.105 | 0.081 | 0.087 |
| text2img plain | 0.004 | 0.003 | 0.000 | 0.004 | 0.003 |
| text2img harmonized | 0.006 | 0.006 | 0.002 | 0.004 | 0.004 |
| combined plain | 0.050 | 0.075 | 0.056 | 0.040 | 0.049 |
| combined harmonized | 0.049 | 0.058 | 0.052 | 0.049 | 0.050 |

## Error direction under corruption

Change vs. clean in FPR and FNR at the strongest level of each corruption (mean over seeds).
Positive ΔFNR = more fakes slip through; positive ΔFPR = more real photos flagged.

### ΔFPR (real → fake)

| model | jpeg 10 | downscale 0.125 | center_crop 0.5 | gaussian_blur 5 | brightness 0.5 | brightness 2 | gaussian_noise 40 |
|---|---|---|---|---|---|---|---|
| faceswap plain | +0.05 | +0.42 | +0.03 | +0.47 | -0.05 | -0.05 | +0.10 |
| faceswap harmonized | +0.07 | +0.53 | -0.04 | +0.58 | +0.00 | -0.02 | +0.16 |
| faceswap plain + aug | -0.02 | -0.02 | +0.01 | +0.02 | -0.03 | +0.03 | +0.04 |
| faceswap harmonized + aug | +0.08 | +0.28 | -0.03 | +0.25 | -0.00 | +0.03 | +0.12 |
| text2img plain | -0.00 | -0.00 | +0.05 | -0.00 | -0.00 | +0.00 | -0.00 |
| text2img harmonized | -0.00 | -0.00 | +0.03 | -0.00 | -0.00 | -0.00 | -0.00 |
| text2img plain + aug | -0.00 | -0.00 | +0.02 | -0.00 | -0.00 | +0.00 | -0.00 |
| text2img harmonized + aug | -0.00 | -0.00 | +0.02 | -0.00 | -0.00 | -0.00 | -0.00 |
| combined plain | +0.03 | +0.37 | +0.11 | +0.42 | -0.04 | -0.04 | +0.04 |
| combined harmonized | +0.01 | +0.39 | +0.01 | +0.48 | +0.00 | -0.01 | +0.10 |
| combined plain + aug | -0.02 | +0.02 | +0.02 | +0.14 | -0.02 | +0.01 | +0.04 |
| combined harmonized + aug | +0.05 | +0.16 | +0.01 | +0.25 | -0.00 | +0.01 | +0.07 |

### ΔFNR (fake → real)

| model | jpeg 10 | downscale 0.125 | center_crop 0.5 | gaussian_blur 5 | brightness 0.5 | brightness 2 | gaussian_noise 40 |
|---|---|---|---|---|---|---|---|
| faceswap plain | +0.47 | +0.04 | +0.31 | +0.08 | +0.31 | +0.53 | +0.61 |
| faceswap harmonized | +0.22 | +0.04 | +0.28 | +0.08 | +0.02 | +0.32 | +0.45 |
| faceswap plain + aug | +0.47 | +0.49 | +0.22 | +0.59 | +0.12 | +0.10 | +0.64 |
| faceswap harmonized + aug | +0.19 | +0.17 | +0.24 | +0.30 | +0.03 | +0.08 | +0.45 |
| text2img plain | +0.47 | +0.86 | +0.06 | +0.83 | +0.19 | +0.30 | +0.96 |
| text2img harmonized | +0.59 | +0.87 | +0.07 | +0.84 | +0.17 | +0.30 | +0.95 |
| text2img plain + aug | +0.23 | +0.38 | +0.06 | +0.31 | +0.07 | +0.16 | +0.56 |
| text2img harmonized + aug | +0.24 | +0.20 | +0.06 | +0.20 | +0.08 | +0.17 | +0.61 |
| combined plain | +0.55 | +0.09 | +0.13 | +0.11 | +0.32 | +0.42 | +0.81 |
| combined harmonized | +0.45 | +0.23 | +0.15 | +0.17 | +0.09 | +0.28 | +0.69 |
| combined plain + aug | +0.49 | +0.43 | +0.12 | +0.36 | +0.09 | +0.13 | +0.76 |
| combined harmonized + aug | +0.30 | +0.22 | +0.12 | +0.24 | +0.05 | +0.15 | +0.63 |

## Example mistakes

`examples/<experiment>_fp.png|csv` and `_fn.png|csv`: the most confident consistent mistakes (wrong in every seed), ranked by seed-mean p(fake).
