# CONTEXT.md — project context for coding sessions

Read this first in every session. Keep it up to date: tick TODOs, log new decisions and
assumptions (with dates) as work progresses.

## Session start: TPU machine checklist (for coding agents)

At the start of every session, check whether you are running ON an ECE661 TPU machine:
`/mnt/group` exists, `/dev/vfio` or `/dev/accel*` is present, or the hostname starts with `ece661-`.
If so, the machine is temporary (its disk is wiped when the session ends), so:

1. If `~/dff_env.sh` does not exist, or `~/venv-dff/bin/python` is missing, run
   `bash scripts/tpu/setup.sh` from the repo root without asking. It is idempotent and only
   touches local disk plus caches in `/mnt/group`. If it fails, show the error and stop.
2. Run `source ~/dff_env.sh` before any `python -m src...` command (each Bash call is a fresh
   shell, so prefix commands: `source ~/dff_env.sh && python -m src.train ...`).
3. If no smoke test has passed on this machine yet in this session, run
   `bash scripts/tpu/run_phase2.sh --smoke` before any long training run.
4. Start long jobs (`run_phase2.sh` without `--smoke`, or any training longer than a few
   minutes) inside tmux so they survive disconnects:
   `tmux new -d -s train "source ~/dff_env.sh && bash scripts/tpu/run_phase2.sh 2>&1 | tee -a /mnt/group/outputs/logs/run_phase2_console.log"`
   then check progress with `tail` on that log. Tell the user the tmux session name.
5. When runs finish, `bash scripts/tpu/collect_results.sh` copies the small result files into
   `outputs/`. Commit/push only when the user asks.
6. Phase 3/5 evaluation (no training): `bash scripts/tpu/run_phase3.sh --quick` first, then
   `bash scripts/tpu/run_phase3.sh` in tmux (resumable; reads checkpoints from /mnt/group/outputs).
7. Phase 4 (augmented training + its evaluation): `bash scripts/tpu/run_phase4.sh --smoke` first,
   then `bash scripts/tpu/run_phase4.sh` in tmux (resumable).
8. Final session: `bash scripts/tpu/export_checkpoints.sh`, then `python -m src.repro_check --device tpu`
   (optionally `--retrain baseline_faceswap`), then `collect_results.sh`. Tell the user the scp commands
   the export script prints (they run them on their laptop).

Ask the user first (these cost the group's TPU budget or are irreversible):
- `ece661 compute start ...` / reserving hours, `ece661 compute stop ...`, `touch /tmp/ece661-busy`.
- Deleting anything under `/mnt/group` (zip cache, outputs, checkpoints).
- Re-running `src.data.scan` / `src.data.split` (changes the committed manifests).

Not on a TPU machine (e.g. the Windows laptop): do NOT run `scripts/tpu/*`; use the normal
commands below.

## Project goal

Build a clean, reproducible PyTorch pipeline for **binary deepfake detection** on the
DeepFakeFace (DFF) dataset, then study robustness (Phase 3–4) and generalisation (Phase 5).

### Research questions
1. How well do lightweight pretrained CNNs detect face swaps vs. fully AI-generated faces?
2. Does one combined detector match task-specific detectors?
3. How much do realistic image transformations (JPEG, resizing, cropping, blur, brightness,
   noise) degrade detection, and does augmentation training recover robustness, and at what clean-accuracy cost?
4. Do detectors generalise across manipulation types (swap ↔ text2img) and to an unseen
   type (SD inpainting)?

## Dataset

Source: Hugging Face `OpenRL/DeepFakeFace` (pinned commit `eb2a54fb…` in `src/data/download.py`).
Four archives, 30,000 JPGs each, all in the IMDB-WIKI layout `NN/<person_id>_<dob>_<year_taken>.jpg`.

| folder | content | label |
|---|---|---|
| `wiki/` | real celebrity faces from IMDB-WIKI | 0 (real) |
| `insight/` | face swaps made with InsightFace | 1 (fake) |
| `text2img/` | fully generated faces, Stable Diffusion v1.5 | 1 (fake) |
| `inpainting/` | faces edited with SD Inpainting | 1 (fake), eval only |

**Verified on the real data (2026-11-19)** — reports in `data/reports/`:
- 120,000 files, **0 corrupted**. Each fake folder has exactly the same 30,000 relative paths as
  `wiki/` → every fake maps 1:1 by name to a wiki image (0 unmatched).
- All 30,000 wiki filenames follow the IMDB-WIKI pattern; all `person_id`s are unique (no person
  has 2+ images), no conflicting birth dates, subfolder = last two digits of the ID.
- **Name ≠ pixels for face swaps.** The filename of an `insight/` image is the identity DONOR (A);
  the pixels (pose, background, body) come from a different TARGET wiki photo (B). pHash: insight
  vs. its own-named wiki image has median distance 32 (= unrelated), while 22,172/30,000 insight
  images are within distance 6 of some other wiki image (11,590 at distance 0). The remaining ~7.8k
  targets are presumably IMDB-WIKI photos not included in DFF. Verified visually.
  `inpainting/` images DO match their own-named source (median distance 4); `text2img/` images are
  unrelated to any wiki image (nearest usually 12–16).
- **Exact duplicates:** 165 groups / 344 files, all wiki+wiki (same photo under different person_ids).
- **Formats/sizes:** all fakes are 512×512 RGB JPEG (~35 KB). Wiki images have 9,202 distinct
  sizes (68–1300 px wide), median aspect 0.76, only 2.8% square, and include PNG (1,005), GIF (36),
  MPO (7), grayscale `L` (2,840) and RGBA (664) files — all with a `.jpg` extension. The fakes are
  the full wiki frame squashed to 512×512 (see "Geometry" below).

## Planned experiments

| phase | experiment | how |
|---|---|---|
| 2 | baselines: `faceswap`, `text2img`, `combined` | `python -m src.train --task <task>` (3 seeds) |
| 3 | robustness: JPEG, resize, crop, blur, brightness, noise × severities | register perturbations in `src/data/transforms.py`, evaluate with `--condition` |
| 4 | augmentation training | `data.train_perturbations` in config, retrain, compare clean vs. perturbed |
| 5 | cross-task + unseen type | `python -m src.evaluate --run <run> --task text2img|insight-task|inpainting` |
| 6 | poster figures, write-up | from committed metrics JSON/CSV |

## Project structure

```
configs/       default.yaml (all defaults), tasks.yaml (detectors), local.example.yaml
data/          COMMITTED metadata only — never images
  metadata/file_index.csv.gz   per-file sha256, size, format, dims, decode-ok, pHash
  splits/master.csv            one row per wiki source: identity, group, split, fake paths
  splits/tasks/<task>.csv      relpath,label,fake_type,source,split (relative paths)
  reports/                     scan_summary, matching, split_summary, identity_overlap, duplicates
src/
  device.py      ALL hardware logic (CUDA→TPU→MPS→CPU, AMP, XLA loader/optimizer step)
  paths.py       dataset-root resolution (CLI > DFF_ROOT > configs/local.yaml)
  config.py      YAML loading + --set overrides
  seed.py        seeds + deterministic settings
  run_dir.py     outputs/<experiment>/<timestamp>_s<seed>_<user>
  engine.py      device-agnostic train/predict loops, DataLoaders
  train.py       multi-seed training entry point
  evaluate.py    evaluate a checkpoint on any task/split/condition
  aggregate.py   mean ± std over seeds (one experiment)
  compare.py     cross-experiment table + figure (Phase 2 comparison)
  sweep.py       evaluate checkpoints under many conditions (suites in configs/eval_suites.yaml)
  report.py      robustness curves/tables + cross-task generalization table from sweep results
  analysis.py    Phase 5 error analysis: FP/FN examples, errors by image property / condition / fake type
  repro_check.py Phase 6: re-evaluate saved checkpoints (exact match) / retrain from saved config
  metrics.py     metrics @0.5, Youden threshold, mean/std
  plots.py       ROC, confusion matrix, training curves
  models/factory.py   torchvision backbones with 1-logit head
  data/  download, scan, match, split, dedup, verify, dataset, transforms, harmonize
scripts/tpu/   setup.sh (session setup), run_phase2.sh (resumable Phase 2 runs),
               run_phase3.sh (Phase 3+5 sweeps + report), run_phase4.sh (augmented training
               + evaluation), export_checkpoints.sh (one tar of all checkpoints), collect_results.sh
tests/         pytest on synthetic data (no dataset needed)
notebooks/     exploration only
outputs/       run outputs (only small json/csv/png/yaml/log committed)
```

## Commands

```bash
# setup
pip install -r requirements.txt                 # (TPU: requirements-tpu.txt)
python -m src.data.download --dest dataset      # opt-in, skips extracted archives
cp configs/local.example.yaml configs/local.yaml  # set dataset_root (or DFF_ROOT)
python -m src.data.verify [--hashes]            # local copy vs committed manifests

# data pipeline (maintainers; outputs are committed)
python -m src.data.scan && python -m src.data.split && python -m src.data.dedup

# train / evaluate
python -m src.train --task faceswap|text2img|combined [--model resnet18] [--seeds 0 1 2] [--device auto] [--harmonize] [--augment]
python -m src.evaluate --run outputs/<exp>/<run> [--task inpainting] [--condition "{name: jpeg, quality: 50}"]
python -m src.aggregate --experiment baseline_faceswap
python -m src.compare        # all experiments -> outputs/comparison/ (table + dot-plot figure)
python -m src.sweep --suite robustness|generalization   # Phase 3 / Phase 5 evaluation of checkpoints
python -m src.report         # -> outputs/robustness/, outputs/generalization/, outputs/augmentation/
python -m src.analysis       # Phase 5 error analysis -> outputs/analysis/ (no torch; needs the dataset for grids)

# tests
python -m pytest -q
```

## Reproducibility rules

1. **Never commit**: dataset images, zips, `configs/local.yaml`, checkpoints (`*.pt`), caches.
   Checkpoints are shared through external storage (shared drive / HF Hub), with run folder names.
2. **No absolute paths in committed files.** Manifests store POSIX paths relative to the dataset root.
3. **Committed manifests are the source of truth.** Everyone trains/tests on the same images.
   Changing `split.*` in `configs/default.yaml` or re-running `src.data.split` changes them — only do this deliberately and note it here.
4. Run `python -m src.data.verify` after getting the data; `src.train` checks the task's files exist before training.
5. All seeds set (Python, NumPy, torch, CUDA, DataLoader workers via `seed_worker` + generator);
   deterministic algorithms with `warn_only=True`. Default: 3 seeds, report mean ± std (sample std, ddof=1).
6. Every run saves its resolved `config.yaml`, `device.json`, metrics, figures; output folders are
   unique per timestamp/seed/user so collaborators never overwrite each other.
7. Pinned dependencies (`requirements*.txt`). TPU uses torch 2.9 (torch_xla constraint) — note this when comparing.
8. Core logic in `src/`, not notebooks.

## Implementation decisions and assumptions

- **Labels**: real = 0, fake = 1; model outputs one logit, `sigmoid` = P(fake); BCEWithLogitsLoss.
- **Baseline**: EfficientNet-B0 (ImageNet weights), full fine-tuning, AdamW lr 1e-4, wd 0.01,
  batch 64, ≤10 epochs, early stopping on val AUROC (patience 3), best checkpoint by val AUROC.
- **Preprocessing**: resize to 224×224 (no crop, aspect ratio not preserved), ImageNet normalisation.
  **No augmentation** in baselines (not even flips).
- **Threshold**: headline metrics at fixed 0.5; val-optimal (Youden J) threshold logged as reference only.
- **Fake → source mapping**: same relative path (extension-insensitive) in the fake folder and `wiki/`.
  Unmatched or corrupted fakes would be excluded from all manifests and counted in `data/reports/matching.json`.
- **Identity**: `person_id` from the wiki filename. In DFF every wiki image has a distinct person_id,
  so identity grouping ≈ per-image grouping. Limitation: the same celebrity under a different ID
  cannot be detected from filenames.
- **Leakage groups** (union-find over wiki sources): same identity, OR any two images of ANY type
  within pHash distance ≤ 6 (each image stands for its by-name source). This ties every face swap's
  donor A to its target photo B. Threshold 6 chosen from the data: unrelated text2img faces reach
  ≤ 6 from a wiki image only 6/30,000 times. Result: 18,382 groups (7,285 singletons, 10,786 pairs,
  largest 15 sources). Whole groups are assigned to splits.
- **Master split**: 70/15/15 by image count over shuffled groups (seed `split.seed`). Every fake
  inherits the split of its source wiki image, for ALL fake types including inpainting → cross-task
  evaluation (Phase 5) is leakage-free and test sources are the same across tasks.
- **Balance**: each task uses sources that have all of its fake types; each source contributes one real
  and one fake image → exactly balanced per split. `combined`: sources of each split are partitioned
  50/50 (largest-remainder rounding) between insight and text2img, so a source never appears twice as a fake.
- **Duplicates**: exact via SHA-256, near via 64-bit pHash (band-bucketed exact search, distance ≤ 6).
  Reported overall, across splits, and per task in `data/reports/duplicates.json`.
  Current result: 0 exact and 0 near-duplicate pairs across splits, in every task. (With the first,
  wiki-only grouping there were 16,755 cross-split pairs, mostly insight↔wiki — see "Name ≠ pixels".)

### Split results (seed 20261119, committed in `data/splits/`)
- Master: train 21,001 / val 4,499 / test 4,500 source wiki images.
- Every task is exactly balanced per split (real = fake = master count). `combined` test:
  2,250 insight + 2,250 text2img fakes (train/val split the same way, ±1).
- Identity overlap across splits: 0 (trivially, as every person_id is unique); leakage groups across splits: 0.

### Geometry: fakes are SQUASHED full frames → keep plain resize (decided 2026-11-19)
DFF fakes were made from the FULL wiki photo resized (aspect-distorted) to 512×512 — not from a
centre crop. Mean abs pixel error between a fake and its source prepared three ways (n≈35 each):
insight vs. target photo: squash 3.3 | centre crop 37.5 | pad 56.3;
inpainting vs. own source: squash 11.8 | centre crop 37.6 | pad 52.5.
So the spec's plain resize to 224×224 distorts real and fake images identically. **Do NOT
centre-crop or pad**: that would make real images undistorted while fakes stay squashed, creating
a new geometric shortcut.

### Processing-history shortcut → `--harmonize` option (implemented 2026-11-19)
Fakes = full frame squashed to 512×512 + manipulation + JPEG; reals = untouched originals of many
sizes/formats (PNG/GIF/MPO). Even at 224×224, resampling scale and JPEG traces differ by class.
Measured fake encoding: 450/450 sampled fakes (150 per type) use exactly the IJG quality-75
tables with 4:2:0 subsampling (= Pillow's default `save`). Resize filter: re-creating face swaps
from their target photo, bicubic matches best (median abs error outside the face 1.07 vs.
bilinear 2.17, lanczos 1.89, nearest 3.69); inpainting can't discriminate (SD re-renders the
whole image). Wiki JPEGs vary (mostly q80; 4:4:4, 4:2:2 and 4:2:0 mixed).

`data.harmonize_real` (CLI `--harmonize`, `src/data/harmonize.py`): REAL images only get a
bicubic full-frame resize to 512×512 + in-memory JPEG q75 4:2:0 round trip, before the normal
transform, in training AND evaluation. Fakes are untouched (re-encoding them would add a second
compression only they have). Deterministic → not augmentation. OFF for the spec baselines;
default experiment name gets `_harmonized` when on. Plan: run each baseline both ways; the gap
measures how much the processing shortcut contributes.

### Still open
- Grayscale: 2,840 real images are grayscale (`L`); check how many fakes are also grayscale.
- Optional sanity baseline: tiny classifier on metadata only (size, format, grayscale).
- **Devices**: all in `src/device.py`. AMP: CUDA bf16 if supported else fp16 + GradScaler; TPU bf16;
  MPS/CPU fp32. TPU: `xm.xla_device()`, `MpDeviceLoader`, `xm.optimizer_step()`, training `drop_last=True`
  (eval batches may have a smaller last batch → one extra XLA compile).
- **Perturbations (Phase 3/4)**: registry in `src/data/transforms.py`; applied to the PIL image at
  native resolution BEFORE resizing (and after harmonize, for harmonized models); classes (not
  lambdas) so they pickle on Windows. Implemented: jpeg(quality), downscale(factor; down+up bicubic),
  center_crop(keep fraction), gaussian_blur(sigma), brightness(factor), gaussian_noise(sigma).
  Blur/noise sigma are defined at 512×512 and multiplied by sqrt(w·h)/512, so a level gives the same
  effect after the 224 resize on reals (many sizes) and fakes (512) — verified: noise std after resize
  5.84 vs 5.85 (512² vs 1024×768), identical blurred-edge profiles. JPEG acts on native 8×8 blocks (not
  rescaled; realistic). Test conditions are deterministic (noise seeded from image content); a
  [low, high] parameter samples per image for Phase 4 training.
- **Augmentation recipe (Phase 4, decided 2026-12-02)**: `augment:` block in configs/default.yaml,
  enabled by `--augment` → `data.train_perturbations = [one_of(p=0.5, choices)]`: with prob 0.5 a
  training image gets ONE corruption chosen uniformly from jpeg q[30,95], downscale [0.35,1.0],
  center_crop [0.7,1.0], blur σ[0,2], brightness [0.7,1.3], noise σ[0,10], strength uniform in range
  (≈ test levels 1–3; levels 4–5 never seen in training). Applied after harmonize (reals), before
  resize; train split only. Same 10 epochs/settings as baselines. Experiments `augment_<task>[_harmonized]`;
  all 18 runs (3 tasks × plain/harmonized × 3 seeds). Random state comes from Python `random`,
  seeded per DataLoader worker (seed_worker).
- **Report variants**: a model = task × preprocessing (plain/harmonized) × training (baseline/augmented).
  Only 3 palette colors are all-pairs CVD-safe, so 4 variants use two channels: color = preprocessing
  (blue plain, orange harmonized), style = training (solid/filled = baseline, dashed/hollow = augmented).
  The Phase 3 figure (robustness_*.png) stays baseline-only (color = task).
- **Sweeps (Phase 3/5)**: `src/sweep.py` evaluates the newest run per (experiment, seed) that has
  checkpoints/best.pt, with the run's own preprocessing (incl. harmonize). One CSV row per condition
  in `<run>/eval/sweep_<suite>.csv` (written atomically; finished conditions skipped → resumable),
  plus per-image predictions `<run>/eval/<suite>/<condition>.csv.gz` (bucket only, not collected).
  Rows include per-fake-type recall/AUROC and specificity.
- **Cross-task naming**: evaluating the face-swap model "on text2img images" = evaluating on the
  `text2img` task's test split (same real test images, text2img fakes).

## Phase 2 results (2026-12-01)

18 runs = 3 tasks × {plain, harmonized} × seeds 0,1,2. All on the course TPU (v6e-1, bf16,
torch 2.9.0+cpu + torch_xla 2.9), EfficientNet-B0 ImageNet, defaults from configs/default.yaml.
~2 min/epoch; ≤10 epochs. Source: `outputs/comparison/comparison.md` (+ per-run folders).
Test split, threshold 0.5, mean ± sample std over seeds:

| task | variant | accuracy | F1 | AUROC |
|---|---|---|---|---|
| faceswap | plain | 0.9372 ± 0.0007 | 0.9375 ± 0.0005 | 0.9863 ± 0.0004 |
| faceswap | harmonized | 0.8989 ± 0.0009 | 0.8974 ± 0.0007 | 0.9702 ± 0.0005 |
| text2img | plain | 0.9967 ± 0.0007 | 0.9967 ± 0.0007 | 0.9998 ± 0.0001 |
| text2img | harmonized | 0.9955 ± 0.0013 | 0.9955 ± 0.0013 | 0.9998 ± 0.0001 |
| combined | plain | 0.9476 ± 0.0026 | 0.9474 ± 0.0027 | 0.9900 ± 0.0003 |
| combined | harmonized | 0.9275 ± 0.0009 | 0.9259 ± 0.0003 | 0.9809 ± 0.0004 |

Per fake type (from predictions_test.csv; recall @0.5 / AUROC vs. all real test images):

| model | real specificity | insight recall | insight AUROC | text2img recall | text2img AUROC |
|---|---|---|---|---|---|
| faceswap plain | 0.933 | 0.942 | 0.986 | – | – |
| faceswap harmonized | 0.913 | 0.885 | 0.970 | – | – |
| combined plain | 0.951 | 0.895 | 0.981 | 0.993 | 0.999 |
| combined harmonized | 0.950 | 0.818 | 0.964 | 0.993 | 0.998 |
| text2img plain / harm. | 0.997 / 0.996 | – | – | 0.996 / 0.995 | 0.9998 / 0.9998 |

Interpretation:
- text2img is near-trivially detectable and unaffected by harmonizing → the detector uses genuine
  generator artefacts, not processing traces.
- Face swaps: harmonizing costs ~3.8 accuracy points and 0.016 AUROC → part of the plain face-swap
  baseline relied on the processing-history shortcut. Harmonized numbers are the more honest estimate.
- Combined: overall score hides weaker face-swap detection (insight recall 0.895 vs. 0.942 dedicated;
  0.818 vs. 0.885 harmonized). Confound: combined trains on half as many insight images (10,500 vs. 21,000).

Caveats:
- Not converged at the 10-epoch cap for faceswap/combined: best epoch = 10 in all plain runs of both
  (early stopping never fired; train loss ~0.05 vs. best val loss ~0.17). text2img stopped early
  (best epochs 2–10). Report as "after 10 epochs (spec)".
- Seed std (~0.001) reflects only init/batch-order randomness on ONE fixed split; it understates
  uncertainty from data/split variation.
- Val-optimal (Youden) thresholds vary widely across seeds (0.16–0.84); headline uses fixed 0.5.
- Checkpoints: `/mnt/group/outputs/<experiment>/<run>/checkpoints/best.pt` (group bucket, not in git).
- Two incomplete run folders from the interrupted session are committed (config/log only, no
  metrics): `baseline_combined/20261201-204617_s2_eric_chen/`, `baseline_text2img/20261130-022340_s2_eric_chen/`.
  Ignored by compare/aggregate; safe to `git rm -r`.

## Phase 3 results — robustness (2026-12-02)

All 18 Phase 2 checkpoints × 31 conditions (clean + 6 corruptions × 5 severities), each model on its
own task's TEST split; TPU, ~2.3 h total (median 13 s/condition; noise 25 s, blur 20 s). Full tables:
`outputs/robustness/robustness.md`; figures `robustness_auroc.png`, `robustness_accuracy.png`.
AUROC (mean over 3 seeds; P = plain, H = harmonized) at clean and the strongest levels:

| condition | faceswap P | faceswap H | text2img P | text2img H | combined P | combined H |
|---|---|---|---|---|---|---|
| clean | 0.986 | 0.970 | 1.000 | 1.000 | 0.990 | 0.981 |
| JPEG q50 | 0.918 | 0.955 | 0.999 | 0.999 | 0.937 | 0.965 |
| JPEG q10 | 0.794 | 0.851 | 0.984 | 0.985 | 0.796 | 0.800 |
| downscale 0.25 | 0.936 | 0.877 | 0.998 | 0.998 | 0.955 | 0.918 |
| downscale 0.125 | 0.830 | 0.701 | 0.950 | 0.976 | 0.829 | 0.677 |
| center crop 0.5 | 0.878 | 0.896 | 0.987 | 0.990 | 0.913 | 0.925 |
| blur σ2 | 0.925 | 0.823 | 0.998 | 0.998 | 0.952 | 0.893 |
| blur σ5 | 0.749 | 0.631 | 0.954 | 0.962 | 0.798 | 0.680 |
| brightness ×0.5 | 0.948 | 0.962 | 0.998 | 0.997 | 0.957 | 0.957 |
| brightness ×2.0 | 0.908 | 0.875 | 0.988 | 0.989 | 0.931 | 0.896 |
| noise σ20 | 0.833 | 0.865 | 0.992 | 0.992 | 0.852 | 0.840 |
| noise σ40 | 0.642 | 0.660 | 0.860 | 0.863 | 0.506 | 0.540 |

Seed std ≤ 0.043 AUROC / 0.059 accuracy (largest at the strongest corruptions).

Findings:
- text2img detector is robust to nearly everything; only noise σ40 and downscale 0.125 hurt.
- Face-swap and combined detectors degrade strongly under blur, strong downscaling, noise and JPEG q10;
  combined plain is at chance under noise σ40.
- Plain vs. harmonized trade-off: harmonized models are MORE robust to JPEG and light noise
  (JPEG q50 0.955 vs 0.918) but much MORE fragile to blur/downscale (blur σ3 0.718 vs 0.861; downscale
  0.125 0.701 vs 0.830). Interpretation (hypothesis): plain models partly read JPEG/processing traces
  (scrambled by recompression); harmonized models rely on fine blending detail (erased by blur).
- Error direction (specificity vs. recall @0.5, from tn/fp/fn/tp): noise, JPEG q10 and brightness make
  FAKES pass as real (e.g. faceswap P recall 0.94 → 0.40 at noise σ20, specificity stays ~0.94) —
  evasion risk. Blur σ3 / downscale 0.125 make REAL images look fake to faceswap/combined models
  (specificity 0.93 → 0.30–0.62); the text2img model instead misses blurred/downscaled fakes
  (recall 0.12–0.58).
- Accuracy falls much more than AUROC → the fixed 0.5 threshold is miscalibrated under corruption even
  where ranking survives.
- Oddity: faceswap P AUROC at JPEG q50 (0.918) < q30 (0.933), consistent in all 3 seeds (q50: 0.928/0.911/
  0.916; q30: 0.938/0.925/0.937). Possibly related to the fakes' own q75 encoding — unverified.

## Phase 5 results — cross-task generalization (2026-12-02)

Each model on the clean TEST split of every task (same real test images; master split → no leakage).
`outputs/generalization/generalization.md`. AUROC (mean ± std over 3 seeds); diagonal = in-distribution:

| trained on | faceswap | text2img | combined | inpainting (unseen) |
|---|---|---|---|---|
| faceswap plain | **0.986** | 0.617 ± 0.013 | 0.802 ± 0.007 | 0.765 ± 0.006 |
| faceswap harmonized | **0.970** | 0.377 ± 0.035 | 0.673 ± 0.018 | 0.504 ± 0.010 |
| text2img plain | 0.570 ± 0.011 | **1.000** | 0.786 ± 0.007 | 0.782 ± 0.014 |
| text2img harmonized | 0.502 ± 0.013 | **1.000** | 0.751 ± 0.007 | 0.723 ± 0.019 |
| combined plain | 0.980 ± 0.001 | 0.999 ± 0.000 | **0.990** | 0.855 ± 0.003 |
| combined harmonized | 0.960 ± 0.001 | 0.998 ± 0.001 | **0.981** | 0.628 ± 0.003 |

Findings:
- No transfer between face swaps and fully generated faces (0.57–0.62 plain). Harmonized face-swap model
  scores 0.38 on text2img (BELOW chance: generated faces rated more real than real photos).
- Unseen inpainting: plain models reach 0.76–0.86, but with harmonize the face-swap model falls to 0.50
  and combined to 0.63 → most apparent generalization of these models to inpainting came from the
  processing shortcut (inpainting fakes share the 512 px + JPEG q75 processing). The text2img model keeps
  0.72 harmonized — hypothesis: inpainting is also Stable Diffusion, sharing generator traces (untested).
- Combined model ≈ dedicated models on each fake type (0.980 vs 0.986 faceswap; 0.999 vs 1.000 text2img).

## Phase 4 results — augmentation training (2026-12-03)

18 augmented runs (`augment_<task>[_harmonized]`, seeds 0–2; recipe under "Implementation decisions"),
same TPU/settings as Phase 2; ~2 min/epoch (augmentation added no training time). Evaluated with the
same robustness (31 conditions) and generalization (4 tasks) suites. Sources:
`outputs/augmentation/augmentation.md`, `augmentation_{auroc,accuracy}.png`, `augmentation_tradeoff.png`.
Checks: clean sweep == test metrics for all 36 runs (≤1e-16); all 558 baseline sweep rows unchanged.

AUROC, mean over seeds (corrupted = mean over the 30 corrupted conditions):

| task | preprocessing | clean base → aug | Δ clean | corrupted base → aug | Δ corrupted | worst base → aug |
|---|---|---|---|---|---|---|
| faceswap | plain | 0.9863 → 0.9844 | −0.0019 | 0.9205 → 0.9434 | +0.0229 | 0.642 → 0.683 |
| faceswap | harmonized | 0.9702 → 0.9710 | +0.0008 | 0.9019 → 0.9248 | +0.0229 | 0.631 → 0.694 |
| text2img | plain | 0.9998 → 0.9999 | +0.0001 | 0.9896 → 0.9980 | +0.0084 | 0.860 → 0.977 |
| text2img | harmonized | 0.9998 → 0.9998 | −0.0000 | 0.9910 → 0.9980 | +0.0070 | 0.863 → 0.974 |
| combined | plain | 0.9900 → 0.9886 | −0.0014 | 0.9292 → 0.9491 | +0.0199 | 0.506 → 0.569 |
| combined | harmonized | 0.9809 → 0.9803 | −0.0006 | 0.9117 → 0.9403 | +0.0286 | 0.540 → 0.654 |

Accuracy @0.5: clean −0.007 to +0.002; corrupted +0.03 to +0.06 (e.g. text2img plain 0.902 → 0.963).

Findings:
- Clean-vs-robustness trade-off is small: clean AUROC changes by ≤0.002 (plain models lose 0.001–0.002,
  harmonized ≈0), while mean corrupted AUROC rises +0.007 to +0.029. 162/180 (90%) corrupted
  model×condition pairs improve; only 1 worsens by >0.01 (combined plain, blur σ5: −0.018).
- Gains are LARGER at the unseen strengths (test levels 4–5) than at the trained ones (1–3):
  mean Δ AUROC +0.03 to +0.06 vs. +0.001 to +0.013 for faceswap/combined; +0.017–0.021 vs. ≈0 for text2img
  (already near-perfect at mild levels).
- text2img becomes almost fully robust (worst case 0.86 → 0.97–0.98; noise σ40 0.86 → 0.97).
- Harmonized models' blur/downscale fragility is reduced but not removed (faceswap blur σ3 0.718 → 0.851
  vs. plain + aug 0.937; downscale 0.125 combined harmonized 0.677 → 0.823). Plain face-swap/combined
  models gain ~nothing at the most extreme blur/downscale (σ5, ×0.125), beyond the trained range.
- Hardest conditions stay hard: noise σ40 for face-swap/combined (0.57–0.70), blur σ5 (0.69–0.78).
- Cross-task (generalization.md): augmentation does NOT improve transfer between manipulation types
  (faceswap→text2img 0.62 → 0.57 plain; text2img→faceswap ≈ unchanged). It LOWERS plain models'
  AUROC on unseen inpainting (faceswap 0.765 → 0.728; combined 0.855 → 0.814) while harmonized models
  are unchanged (0.504 → 0.509; 0.628 → 0.625) — consistent with augmentation (esp. JPEG/resampling)
  scrambling the processing-trace shortcut that plain models used to "detect" inpainting.

## Phase 5 results — error analysis (2026-12-03)

`python -m src.analysis` (no torch; laptop, ~90 s incl. a pixel-based grayscale check of the 4,500
real test images, cached in outputs/cache). Inputs: committed `predictions_test.csv` (clean, all 36
models), robustness/generalization sweep CSVs, file index, local dataset (for grids). Outputs in
`outputs/analysis/`: `analysis.md`, `errors_by_property.{csv,png}`, `errors_by_type.csv`,
`errors_by_condition.csv` + `errors_by_condition_{fpr,fnr}.png` (heatmaps), and
`examples/<experiment>_{fp,fn}.{csv,png}` (most confident mistakes made by ALL 3 seeds).

Findings:
- **Fake type matters most.** Combined model misses face swaps far more than generated faces:
  FNR insight 0.105 vs. text2img 0.007 (harmonized 0.182 vs. 0.007); augmentation does not change this
  (0.122 / 0.186). Clean FPR on real images: faceswap 0.067–0.087, combined 0.044–0.050, text2img ≤0.004.
- **Most individual errors are borderline, not systematic.** Only 15–42% of images a model gets wrong in
  some seed are wrong in all 3 seeds (faceswap plain: 319 of 850; combined plain: 251 of 728).
- **Image properties have modest effects on false positives** (clean, real images):
  grayscale (612 by pixels; 445 stored as grayscale — 167 B&W photos are stored as RGB) is NOT flagged
  more (faceswap plain 0.063 vs. colour 0.068). Non-portrait photos are flagged more: faceswap plain
  portrait 0.058 vs. square-ish 0.085 / landscape 0.089; harmonized 0.075 vs. 0.095 / 0.127; text2img
  0.001 vs. 0.015 for square-ish (small counts: ~3 vs ~8 images per seed). Hypothesis (untested): the
  geometry of the final square resize interacts with what the models learned from the fakes.
  1970–1999 photos are flagged more by faceswap plain (0.105 vs. 0.055 for 2010+; n=389). PNG files
  slightly more for combined plain (0.084 vs. 0.047; n=154). Sizes < 150 px: n=34, too few to conclude.
- **Error direction under corruption** (Δ vs. clean at the strongest level): baseline face-swap/combined
  models flag REAL images under blur σ5 / downscale ×0.125 (ΔFPR +0.37 to +0.58) and let FAKES through
  under noise σ40, JPEG q10, brightness ×2 (ΔFNR up to +0.81). Augmentation flips the blur/downscale
  failure for plain models: ΔFPR ≈ 0 but ΔFNR +0.36 to +0.59 — similar AUROC, opposite mistakes (blurry
  images are now called real). text2img baseline lets fakes through under downscale/blur/noise
  (ΔFNR +0.83 to +0.96); augmentation roughly halves that.
- **Example mistakes (qualitative, from the grids):** face-swap false positives are real photos where the
  face is small (full-body, sports and stage shots), all p(fake) ≈ 1.00; face-swap false negatives
  include swaps in group photos, old black-and-white photos and partly covered faces. text2img false
  positives are non-photographic or heavily retouched images (a comic-book cover, sepia and studio
  portraits) — also showing that the "real" IMDB-WIKI class contains some non-photos (dataset noise).
- Poster note: the grids show identifiable real people; label them clearly as model errors on real
  photographs, not as claims about the people.

## TODO

## Phase 1 — Setup and Data
- [x] Write the opt-in download script and the local path config (configs/local.example.yaml).
- [x] Configure local paths to each extracted DeepFakeFace archive.
- [x] Write the dataset-vs-manifest consistency check for teammates.
- [x] Inspect image counts, file types, dimensions, and corrupted files.
- [x] Confirm correspondence between real and fake filenames/identities.
- [x] Create one reproducible master split manifest keyed by source wiki image.
- [x] Validate class balance and absence of duplicate images (exact + perceptual) across splits.
- [x] Report identity overlap across splits.
- [x] Decide geometry handling: keep plain resize (fakes are squashed full frames; no centre crop).
- [x] Add the `--harmonize` switch (real images get the fakes' 512×512 + JPEG q75 processing).
- [x] Grayscale check — done in Phase 5 (pixel-based; grayscale real photos are NOT flagged more).
- [ ] Optional: metadata-only shortcut baseline (classifier on size/format/mode only).

## Phase 2 — Baseline Models
- [x] First TPU session: setup.sh + `run_phase2.sh --smoke`; fix any TPU-path issues; time one full run.
- [x] Train face-swap detector: wiki vs. insight.
- [x] Train AI-generated-image detector: wiki vs. text2img.
- [x] Train combined detector: wiki vs. insight + text2img (fakes subsampled 50/50).
- [x] Run each baseline with 3 seeds and report mean ± std.
- [x] Re-run each baseline with `--harmonize` and compare (processing-shortcut check).
- [x] Compare clean test performance across all models (`outputs/comparison/`; see "Phase 2 results").
- [x] Save checkpoints, metrics, ROC curves, and confusion matrices (18/18 runs; checkpoints in the group bucket).
- [ ] Optional: re-run faceswap + combined with `--set train.epochs=20` (not converged at 10; ~4 TPU h).
- [ ] Cleanup: `git rm -r` the two incomplete run folders listed under "Phase 2 results". (Removed in
      2bb8c7d but re-added by collect_results.sh in "phase 3 outputs"; the script now skips unfinished
      runs, so removing them again is final.)

## Phase 3 — Robustness Evaluation
- [x] Implement JPEG compression at several severity levels.
- [x] Implement image resizing/downsampling.
- [x] Implement center/random cropping. (center crop for test; random crop not needed yet — add for Phase 4 if wanted)
- [x] Implement Gaussian blur.
- [x] Implement brightness adjustments.
- [x] Implement Gaussian noise.
- [x] Measure performance degradation by transformation and severity. (see "Phase 3 results")
- [x] Create accuracy/AUROC-versus-severity plots. (outputs/robustness/robustness_{auroc,accuracy}.png)

## Phase 4 — Augmentation Training
- [x] Add realistic transformations to the training pipeline. (`--augment`; recipe in configs/default.yaml)
- [x] Retrain baseline models with augmentation. (18/18 runs, see "Phase 4 results")
- [x] Compare clean-image performance against baseline models.
- [x] Compare transformed-image performance against baseline models.
- [x] Document the clean-performance versus robustness tradeoff. (`augmentation_tradeoff.png` + findings)

## Phase 5 — Generalization and Analysis
- [x] Test face-swap detector on text2img images. (see "Phase 5 results")
- [x] Test AI-generated-image detector on insight face swaps.
- [x] Test all models on inpainting images as an unseen manipulation type.
- [x] Identify and save representative false positives and false negatives. (`outputs/analysis/examples/`)
- [x] Analyze whether mistakes correlate with transformations or fake type. (see "Phase 5 results — error analysis")

## Phase 6 — Final Deliverables
- [ ] Create final visualizations for the poster.
- [ ] Write results and limitations.
- [ ] Document dataset bias and scope: conclusions apply primarily to celebrity face images.
- [x] Ensure all experiments are reproducible from saved configs and split manifests.
      (`outputs/reproducibility/repro_check.md`: 13/13 reproduced — see work log 2026-12-03)

## Work log
- 2026-11-19: Project scaffolded (code, configs, tests). Unit tests + end-to-end CLI run pass on
  synthetic data (CPU, torch 2.14.1). Same-seed runs reproduce identical losses on CPU.
- 2026-11-19: Real-data Phase 1 done: scan (file index), split, dedup; reports committed. Found the
  face-swap donor/target issue and switched to cross-type pHash grouping (threshold 6) → 0 cross-split
  duplicates. Folder listing switched to os.walk (rglob was very slow on the mounted drive); scan
  cache recovers from interrupted writes. Training/eval smoke-tested on 44 real images incl.
  PNG/GIF/grayscale/RGBA wiki files (EfficientNet-B0 and ResNet-18, random init, CPU).
  Not yet tested: ImageNet weight download, CUDA/MPS/TPU code paths (no such hardware/network here).
- 2026-11-19: Decided to keep plain resize (fakes are squashed full frames; centre crop would add a
  shortcut). Measured the fakes' encoding and added the `--harmonize` switch (+3 tests, 19 total
  passing; harmonized smoke run on real images OK).
- 2026-11-20: Added `src/compare.py` (Phase 2 comparison: newest run per seed per experiment →
  mean ± std table + dot plot; dots not bars because metrics sit near 1.0). +2 tests. `.md` files
  under outputs/ are now committed (comparison.md).
- 2026-11-20: Compute = course TPU sessions (v6e-1, ephemeral disk, only /mnt/group persists,
  30-min idle cleanup, ≤2 sessions). Added scripts/tpu/: setup.sh (venv on local disk with pip cache
  in the bucket; dataset zips cached in /mnt/group/dff_zips and extracted to ~/dff; writes
  ~/dff_env.sh with PJRT_DEVICE=TPU, DFF_ROOT, DFF_OUTPUT_ROOT=/mnt/group/outputs),
  run_phase2.sh (one job per experiment×seed, skips finished runs → resumable across sessions;
  --smoke; --variants to split across 2 machines; aggregates + compares at the end),
  collect_results.sh (copies small files to outputs/, skips checkpoints and smoke runs).
  Code changes: DFF_OUTPUT_ROOT env var sets output_root (and aggregate/compare defaults);
  download.py --zip-cache and re-extracts incomplete folders; repeated --set flags accumulate;
  compare/collect ignore smoke_* experiments; TPU detection prefers torch_xla.device().
  Whole flow tested on CPU with a stand-in bucket (setup, smoke, full run, resume, collect);
  NOT yet run on a real TPU.
- 2026-11-29: First real TPU session (course VM: Ubuntu 22.04, Python 3.10, user eric_chen).
  Fixes to scripts/tpu/setup.sh: (1) python3.10-venv was missing → a broken venv (no pip) is now
  detected and rebuilt, apt runs non-interactively; (2) torch/torchvision are installed from the
  CPU wheel index first — PyPI's Linux torch pulls ~3 GB of NVIDIA CUDA libs useless on TPU; pip
  output no longer hidden; (3) Python must be 3.10–3.12 (libtpu 0.0.21 has no 3.13 wheels);
  (4) `import torch_xla` failed with KeyError: 'ACCELERATOR_TYPE' because the VM's GCE `tpu-env`
  metadata lacks that field → setup.sh / ~/dff_env.sh now set torch_xla's env-var override:
  TPU_SKIP_MDS_QUERY=1, TPU_ACCELERATOR_TYPE=v6e-1 (or the `accelerator-type` metadata value),
  TPU_WORKER_ID=0, TPU_WORKER_HOSTNAMES=localhost, TPU_PROCESS_BOUNDS=1,1,1,
  TPU_CHIPS_PER_PROCESS_BOUNDS=1,1,1. Any Python on the TPU VM must run with these set
  (`source ~/dff_env.sh`).
- 2026-11-30: A session expired mid-run; a new session hit ZONE_RESOURCE_POOL_EXHAUSTED in
  europe-west4-a (Google capacity) → retry later or `ece661 compute start ... --zone <allowed zone>`.
  run_phase2.sh resumed correctly (skipped finished seeds).
- 2026-12-01: Phase 2 complete (18/18 runs, commit "stage 2 training"); results recorded in
  "Phase 2 results". Next: Phase 3 (perturbations + robustness sweep over the saved checkpoints).
- 2026-12-01: Decided to keep the 10-epoch checkpoints (spec) for Phases 3/5. Implemented the six
  corruptions, `configs/eval_suites.yaml`, `src/sweep.py`, `src/report.py`, `scripts/tpu/run_phase3.sh`
  (`--quick` check uses a temp suites file via `--suites-file`). Report figures: color = task,
  dashed/square = harmonized, shared y-axis across panels, x-axis in parameter units with severity
  increasing to the right (clean = dotted line). +9 tests (30 total). Whole flow tested on CPU with
  synthetic data (quick check, full sweep, interrupt + resume, report, collect). Not yet run on TPU.
  Rough cost estimate: 18 runs × 35 conditions; measure with `--quick` first.
- 2026-12-02: Phase 3 + Phase 5 cross-task sweeps complete on TPU (commit "phase 3 outputs"; 18×31 +
  18×4 conditions, ~2.3 h for robustness). Results recorded above. Fixed report figures: the shared y-axis
  had clipped every curve below ~0.75 (top limit was set per panel, freezing the bottom) → range now set
  once from all curves incl. std bands, plus a dashed chance line at 0.5; legend moved to its own row
  (it overlapped the title). `load_suites` moved to `config.load_eval_suites` so `src.report` no longer
  imports torch (runs on the laptop). Figures regenerated from the committed sweep CSVs.
  Per-image predictions for error analysis: /mnt/group/outputs/<exp>/<run>/eval/<suite>/*.csv.gz.
  Next: Phase 4 (augmentation training) — not started; Phase 5 error analysis (FP/FN examples).
- 2026-12-02: Phase 3/5 outputs verified: sweep clean metrics equal Phase 2 test metrics to 1e-16 for
  all 18 runs; generalization diagonal == robustness clean; all 9,000 test images per condition;
  severity curves monotonic except the noted JPEG q50/q30 dip.
- 2026-12-02: Phase 4 code (user chose: all 18 runs, recipe as proposed): `one_of` perturbation,
  `augment:` preset + `--augment`, `augment_*` experiments found by sweep/report/compare (old sweep
  CSVs without an `augmented` column are read as baseline), report section `outputs/augmentation/`
  (table with Δ, per-task curves, trade-off plot), compare encodes 4 variants, `run_phase2.sh --augment`,
  `run_phase4.sh` (smoke / train / eval, resumable). +3 tests (33 total). Tested on CPU with
  synthetic data end to end. Not yet run on TPU.
- 2026-12-03: Phase 4 complete on TPU (commit "phase 5 outputs"): 18/18 augmented runs + both sweeps.
  Results recorded in "Phase 4 results". Figure polish in src/report.py: legend line samples lengthened
  (handlelength 4.5; short samples made solid/dashed look alike), trade-off labels placed without
  collisions. Figures regenerated on the laptop from the committed CSVs.
  Remaining: Phase 5 FP/FN examples + error analysis (per-image predictions are in the bucket only:
  /mnt/group/outputs/<exp>/<run>/eval/<suite>/*.csv.gz — copy them down once), Phase 6 deliverables.
- 2026-12-03: Phase 5 error analysis done on the laptop WITHOUT the TPU: it only needed the committed
  clean predictions + sweep CSVs (the bucket's per-condition predictions were not needed). `src/analysis.py`
  (+3 tests, 36 total). Grayscale is detected from pixels (stored mode missed 167 B&W photos saved as RGB).
  Results in "Phase 5 results — error analysis". Note: a device_commit_files call once did not take effect
  (stale file on the laptop) — verify with md5sum after copying files over.
- 2026-12-03: Final-session tooling: `scripts/tpu/export_checkpoints.sh` (tar of best.pt + config.yaml +
  metrics.json for every finished baseline_/augment_ run, written to /mnt/group/exports with .sha256;
  restores with `tar -xf ... -C outputs`) and `src/repro_check.py` (re-evaluate lowest seed per experiment,
  exact match required; optional `--retrain` from saved config into repro_<exp>, tolerance AUROC 0.005 /
  acc 0.01). compare.py now ignores repro_*/_quick* experiments and analysis/reproducibility folders.
  +1 test (37 total). Dry-run on CPU with synthetic data: 9/9 checks reproduced, archive verified.
- 2026-12-03: Final TPU session: checkpoints exported and downloaded via WSL (`scp` from Windows
  PowerShell cannot resolve the ece661-* host alias — it lives in WSL's ~/.ssh/config) to
  Downloads/checkpoints_20261203.tar (36 runs, sha256 verified); user uploads it to the shared drive.
  Reproducibility (commit "Reproducibility check", run on the TPU): 13/13 reproduced. Re-evaluating
  seed 0 of all 12 experiments from checkpoint + saved config + committed manifests gives IDENTICAL
  metrics (max diff 0, same confusion matrices); retraining baseline_faceswap seed 0 from its saved
  config (experiment repro_baseline_faceswap) gave a bit-identical result (test AUROC 0.985923, acc
  0.936444) — i.e. TPU training here is deterministic, not just evaluation.
  Gotcha: collect_results.sh copied the TPU's report figures (made with older report code) over the
  fixed laptop figures; regenerated with `python -m src.report` on the laptop. After collecting, rerun
  the report locally if report code changed since the TPU run.
  collect_results.sh now skips run folders without metrics.json (unfinished runs had been re-added).
  `.gitignore` now ignores *.tar / *.tar.sha256.
- **(Done 2026-12-03 except reproducibility results)** copy the 36 checkpoints (`best.pt`, ~16 MB each) out of
  /mnt/group before the course deletes it, and run the Phase 6 reproducibility check (re-evaluate one
  checkpoint, match its metrics.json). Optional: 20-epoch reruns.
