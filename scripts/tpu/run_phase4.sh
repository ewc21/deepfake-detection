#!/usr/bin/env bash
# Phase 4: train all models WITH the augmentation recipe (configs/default.yaml -> augment:),
# then evaluate them with the Phase 3 robustness + Phase 5 generalization suites, then build the
# report (baseline vs. augmented). Resumable end to end: finished training seeds and finished
# evaluation conditions are skipped, so after a session expires just run setup.sh and re-run.
#
#   source ~/dff_env.sh && tmux new -s aug
#   bash scripts/tpu/run_phase4.sh --smoke          # minutes: 1 epoch on 512 images with augmentation
#   bash scripts/tpu/run_phase4.sh                  # 3 tasks x {plain, harmonize} x 3 seeds + evaluation
#   bash scripts/tpu/run_phase4.sh --variants plain       # split across 2 machines:
#   bash scripts/tpu/run_phase4.sh --variants harmonize   #   one variant per machine
#   bash scripts/tpu/run_phase4.sh --train-only     # skip evaluation (e.g. run it later / elsewhere)
#
# Options: --tasks "faceswap text2img combined"  --variants "plain harmonize"  --seeds "0 1 2"
#          --device tpu  --num-workers N (evaluation)  --train-only  --eval-only  --smoke
#          anything after --  is passed to src.train (e.g. -- --set train.epochs=12)
set -uo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_DIR"
TASKS="faceswap text2img combined"
VARIANTS="plain harmonize"
SEEDS="0 1 2"
DEVICE="tpu"
NW=""
TRAIN=1
EVAL=1
SMOKE=0
EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --tasks) TASKS="$2"; shift 2 ;;
    --variants) VARIANTS="$2"; shift 2 ;;
    --seeds) SEEDS="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --num-workers) NW="$2"; shift 2 ;;
    --train-only) EVAL=0; shift ;;
    --eval-only) TRAIN=0; shift ;;
    --smoke) SMOKE=1; shift ;;
    --) shift; EXTRA=("$@"); break ;;
    -h|--help) sed -n '2,17p' "$0"; exit 0 ;;
    *) echo "Unknown option: $1 (see --help)"; exit 2 ;;
  esac
done
: "${DFF_OUTPUT_ROOT:?Run 'source ~/dff_env.sh' first.}"

if [ "$SMOKE" = 1 ]; then
  exec bash scripts/tpu/run_phase2.sh --augment --smoke --device "$DEVICE" -- "${EXTRA[@]}"
fi

FAILED=0
if [ "$TRAIN" = 1 ]; then
  echo -e "\033[1m==> Phase 4 training (augmented)\033[0m"
  bash scripts/tpu/run_phase2.sh --augment --tasks "$TASKS" --variants "$VARIANTS" --seeds "$SEEDS" \
    --device "$DEVICE" -- "${EXTRA[@]}" || FAILED=$((FAILED+1))
fi

if [ "$EVAL" = 1 ]; then
  EXPS=""
  for t in $TASKS; do for v in $VARIANTS; do
    if [ "$v" = "harmonize" ]; then EXPS="$EXPS augment_${t}_harmonized"; else EXPS="$EXPS augment_${t}"; fi
  done; done
  echo -e "\n\033[1m==> Phase 4 evaluation (robustness + generalization) of:$EXPS\033[0m"
  NWARG=(); [ -n "$NW" ] && NWARG=(--num-workers "$NW")
  bash scripts/tpu/run_phase3.sh --experiments "${EXPS# }" --seeds "$SEEDS" --device "$DEVICE" "${NWARG[@]}" \
    || FAILED=$((FAILED+1))
fi
echo -e "\nPhase 4 done. Failed steps: $FAILED."
echo "Baseline vs. augmented: $DFF_OUTPUT_ROOT/augmentation/augmentation.md (+ figures)"
echo "Copy small result files into the repo: bash scripts/tpu/collect_results.sh"
[ "$FAILED" -eq 0 ]
