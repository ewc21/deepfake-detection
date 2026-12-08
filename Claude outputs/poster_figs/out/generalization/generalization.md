# Cross-task generalization (Phase 5)

Rows: trained model. Columns: clean TEST split of each task (same real test images; fakes of that task's type). Diagonal = in-distribution. Mean ± std over seeds.

## AUROC

| trained on | faceswap | text2img | combined | inpainting |
|---|---|---|---|---|
| faceswap plain | **0.9863 ± 0.0004** | 0.6168 ± 0.0129 | 0.8015 ± 0.0066 | 0.7649 ± 0.0058 |
| faceswap harmonized | **0.9702 ± 0.0005** | 0.3772 ± 0.0352 | 0.6733 ± 0.0181 | 0.5043 ± 0.0098 |
| faceswap plain + aug | **0.9844 ± 0.0009** | 0.5706 ± 0.0462 | 0.7773 ± 0.0224 | 0.7284 ± 0.0204 |
| faceswap harmonized + aug | **0.9710 ± 0.0006** | 0.3984 ± 0.0119 | 0.6850 ± 0.0047 | 0.5085 ± 0.0052 |
| text2img plain | 0.5696 ± 0.0111 | **0.9998 ± 0.0001** | 0.7857 ± 0.0070 | 0.7821 ± 0.0140 |
| text2img harmonized | 0.5015 ± 0.0130 | **0.9998 ± 0.0001** | 0.7509 ± 0.0066 | 0.7232 ± 0.0192 |
| text2img plain + aug | 0.5641 ± 0.0051 | **0.9999 ± 0.0000** | 0.7831 ± 0.0037 | 0.7662 ± 0.0106 |
| text2img harmonized + aug | 0.5117 ± 0.0160 | **0.9998 ± 0.0000** | 0.7552 ± 0.0083 | 0.7143 ± 0.0134 |
| combined plain | 0.9796 ± 0.0006 | 0.9987 ± 0.0002 | **0.9900 ± 0.0003** | 0.8554 ± 0.0030 |
| combined harmonized | 0.9603 ± 0.0008 | 0.9978 ± 0.0005 | **0.9809 ± 0.0004** | 0.6276 ± 0.0025 |
| combined plain + aug | 0.9767 ± 0.0003 | 0.9988 ± 0.0003 | **0.9886 ± 0.0002** | 0.8142 ± 0.0077 |
| combined harmonized + aug | 0.9602 ± 0.0023 | 0.9976 ± 0.0004 | **0.9803 ± 0.0011** | 0.6249 ± 0.0093 |

## Accuracy @0.5

| trained on | faceswap | text2img | combined | inpainting |
|---|---|---|---|---|
| faceswap plain | **0.9372 ± 0.0007** | 0.4990 ± 0.0094 | 0.7199 ± 0.0053 | 0.5931 ± 0.0074 |
| faceswap harmonized | **0.8989 ± 0.0009** | 0.4713 ± 0.0044 | 0.6859 ± 0.0027 | 0.5014 ± 0.0021 |
| faceswap plain + aug | **0.9304 ± 0.0029** | 0.4880 ± 0.0017 | 0.7110 ± 0.0005 | 0.5593 ± 0.0138 |
| faceswap harmonized + aug | **0.9005 ± 0.0013** | 0.4714 ± 0.0071 | 0.6877 ± 0.0036 | 0.5008 ± 0.0039 |
| text2img plain | 0.5011 ± 0.0004 | **0.9967 ± 0.0007** | 0.7488 ± 0.0004 | 0.5658 ± 0.0059 |
| text2img harmonized | 0.4997 ± 0.0001 | **0.9955 ± 0.0013** | 0.7478 ± 0.0006 | 0.5528 ± 0.0076 |
| text2img plain + aug | 0.5006 ± 0.0002 | **0.9961 ± 0.0004** | 0.7488 ± 0.0002 | 0.5586 ± 0.0084 |
| text2img harmonized + aug | 0.4998 ± 0.0003 | **0.9960 ± 0.0010** | 0.7478 ± 0.0007 | 0.5510 ± 0.0101 |
| combined plain | 0.9193 ± 0.0007 | 0.9723 ± 0.0018 | **0.9476 ± 0.0026** | 0.6631 ± 0.0117 |
| combined harmonized | 0.8812 ± 0.0021 | 0.9704 ± 0.0035 | **0.9275 ± 0.0009** | 0.5598 ± 0.0061 |
| combined plain + aug | 0.9105 ± 0.0026 | 0.9721 ± 0.0020 | **0.9434 ± 0.0013** | 0.6140 ± 0.0128 |
| combined harmonized + aug | 0.8817 ± 0.0020 | 0.9724 ± 0.0021 | **0.9290 ± 0.0011** | 0.5516 ± 0.0054 |

Accuracy on another task's split mixes real-image specificity with fake recall; AUROC is the threshold-free comparison.
