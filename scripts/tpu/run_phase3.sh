#!/usr/bin/env bash
# Phase 3 robustness sweep + Phase 5 cross-task evaluation over the saved Phase 2 checkpoints,
# then tables/figures. Resumable: finished conditions are skipped, so after a session expires,
# run setup.sh in a new session and re-run the same command.
#
#   source ~/dff_env.sh && tmux new -s eval
#   bash scripts/tpu/run_phase3.sh                    # both suites, all 18 runs
#   bash scripts/tpu/run_phase3.sh --suites robustness
#   bash scripts/tpu/run_phase3.sh --seeds "0"        # quicker: seed 0 only (no std)
#   bash scripts/tpu/run_phase3.sh --quick            # check: 1 run, 1 corruption level, ~minutes
#
# Options: --suites "robustness generalization"  --seeds "0 1 2"  --experiments "baseline_faceswap ..."
#          --device tpu  --num-workers N (default: min(8, CPUs))  --quick
# Checkpoints are read from $DFF_OUTPUT_ROOT/<experiment>/<run>/checkpoints/best.pt (group bucket).
set -uo pipefail
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$PROJECT_DIR"
SUITES="robustness generalization"
SEEDS=""
EXPS=""
DEVICE="tpu"
NW="$(nproc 2>/dev/null || echo 4)"; [ "$NW" -gt 8 ] && NW=8
QUICK=0
while [ $# -gt 0 ]; do
  case "$1" in
    --suites) SUITES="$2"; shift 2 ;;
    --seeds) SEEDS="$2"; shift 2 ;;
    --experiments) EXPS="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --num-workers) NW="$2"; shift 2 ;;
    --quick) QUICK=1; shift ;;
    -h|--help) sed -n '2,17p' "$0"; exit 0 ;;
    *) echo "Unknown option: $1 (see --help)"; exit 2 ;;
  esac
done
: "${DFF_OUTPUT_ROOT:?Run 'source ~/dff_env.sh' first.}"
: "${DFF_ROOT:?Run 'source ~/dff_env.sh' first.}"
OUT="$DFF_OUTPUT_ROOT"
mkdir -p "$OUT/logs"
if [ -z "${TMUX:-}" ] && [ -z "${STY:-}" ]; then
  echo -e "\033[33mWARNING: not inside tmux/screen — the sweep stops if your SSH connection drops.\033[0m"
  echo "Recommended: tmux new -s eval   (reattach later with: tmux attach -t eval)"; sleep 5
fi

if [ "$QUICK" = 1 ]; then
  # Self-contained check in a scratch copy: one faceswap run, clean + JPEG 50, generalization clean.
  echo "Quick check: copying one faceswap run into $OUT/_quick_check ..."
  RUN="$(ls -d "$OUT"/baseline_faceswap/*/ 2>/dev/null | while read -r d; do [ -f "$d/checkpoints/best.pt" ] && echo "$d"; done | tail -1)"
  [ -n "$RUN" ] || { echo "No baseline_faceswap run with a checkpoint under $OUT"; exit 1; }
  Q="$OUT/_quick_check/baseline_faceswap"; rm -rf "$OUT/_quick_check"; mkdir -p "$Q"
  cp -r "$RUN" "$Q/"; rm -rf "$Q"/*/eval
  QYAML="$(mktemp --suffix=.yaml)"   # reduced suites for the check; the committed config is untouched
  python - "$QYAML" <<'EOF'
import sys, yaml
s = yaml.safe_load(open("configs/eval_suites.yaml"))
s["robustness"]["corruptions"] = {"jpeg": {**s["robustness"]["corruptions"]["jpeg"], "values": [50]}}
s["generalization"]["eval_tasks"] = ["faceswap", "text2img"]
yaml.safe_dump(s, open(sys.argv[1], "w"))
EOF
  for s in robustness generalization; do
    python -m src.sweep --suite "$s" --suites-file "$QYAML" --runs-root "$OUT/_quick_check" \
      --device "$DEVICE" --num-workers "$NW" || exit 1
  done
  python -m src.report --runs-root "$OUT/_quick_check" --suites-file "$QYAML" > /dev/null || exit 1
  echo -e "\n\033[1mQuick check passed.\033[0m Per-condition times are in the log lines above ('...s')."
  echo "Full sweep = 18 runs x 31 robustness conditions + 18 x 4 generalization conditions."
  rm -rf "$OUT/_quick_check"
  exit 0
fi

ARGS=(--runs-root "$OUT" --device "$DEVICE" --num-workers "$NW")
[ -n "$SEEDS" ] && ARGS+=(--seeds $SEEDS)
[ -n "$EXPS" ] && ARGS+=(--experiments $EXPS)
START=$(date +%s); FAILED=0
for suite in $SUITES; do
  log="$OUT/logs/sweep_${suite}_$(date +%Y%m%d-%H%M%S).log"
  echo -e "\n\033[1m==> Sweep: $suite\033[0m  (log: $log)"
  python -m src.sweep --suite "$suite" "${ARGS[@]}" 2>&1 | tee "$log"
  [ "${PIPESTATUS[0]}" -ne 0 ] && { echo -e "\033[31m[fail] $suite — see $log\033[0m"; FAILED=$((FAILED+1)); }
done
echo -e "\n\033[1m==> Report\033[0m"
python -m src.report --runs-root "$OUT" || FAILED=$((FAILED+1))
echo -e "\nDone in $(( ($(date +%s) - START) / 60 )) min. Failed steps: $FAILED. Results: $OUT/robustness, $OUT/generalization"
echo "Copy small result files into the repo: bash scripts/tpu/collect_results.sh"
[ "$FAILED" -eq 0 ]
