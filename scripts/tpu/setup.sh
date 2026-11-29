#!/usr/bin/env bash
# One-command setup of a fresh ECE661 TPU session (v6e-1). Safe to re-run.
#
#   git clone <your repo url> ~/deepfake-detection      # first, on the TPU machine
#   bash ~/deepfake-detection/scripts/tpu/setup.sh
#   source ~/dff_env.sh                                 # in every new shell afterwards
#
# What it does (the machine's disk is wiped when the session ends, so most steps repeat
# every session; anything slow is cached in the group bucket):
#   1. checks the group bucket (/mnt/group) and Python (3.10-3.12: libtpu 0.0.21 wheels)
#   2. creates a virtualenv on local disk and installs requirements-tpu.txt (CPU-only torch +
#      torch_xla[tpu]; ~5 min, with download progress shown)
#   3. puts the dataset on LOCAL disk: zips are cached in /mnt/group/dff_zips (downloaded
#      from Hugging Face only the first time), then extracted to ~/dff
#   4. writes configs/local.yaml and ~/dff_env.sh (venv + DFF_ROOT, DFF_OUTPUT_ROOT, PJRT_DEVICE)
#   5. checks the local data against the committed manifests and that the TPU is visible
#
# Overridable with environment variables: GROUP_DIR, LOCAL_DATA, VENV, PYTHON, DFF_USER.
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
GROUP_DIR="${GROUP_DIR:-/mnt/group}"
LOCAL_DATA="${LOCAL_DATA:-$HOME/dff}"
VENV="${VENV:-$HOME/venv-dff}"
PYTHON="${PYTHON:-python3}"
ZIP_CACHE="$GROUP_DIR/dff_zips"
OUTPUT_ROOT="$GROUP_DIR/outputs"
ENV_FILE="$HOME/dff_env.sh"

step() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
die()  { printf '\033[31mERROR: %s\033[0m\n' "$*" >&2; exit 1; }

cd "$PROJECT_DIR"

# --------------------------------------------------------------------------- 1. checks
step "1/5 Checking group bucket and Python"
[ -d "$GROUP_DIR" ] || die "$GROUP_DIR not found. Checkpoints must go to the group bucket (machine disk is deleted)."
touch "$GROUP_DIR/.dff_write_test" 2>/dev/null && rm -f "$GROUP_DIR/.dff_write_test" \
  || die "$GROUP_DIR is not writable."
mkdir -p "$ZIP_CACHE" "$OUTPUT_ROOT"
command -v "$PYTHON" >/dev/null || die "$PYTHON not found."
PYV="$("$PYTHON" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')"
case "$PYV" in
  3.10|3.11|3.12) echo "Python $PYV OK" ;;
  *) die "Python $PYV: torch_xla 2.9 with libtpu 0.0.21 needs 3.10-3.12. Set PYTHON=python3.10 (or 3.11/3.12)." ;;
esac
df -h "$HOME" | tail -1 | awk '{print "Local disk free: " $4 " (dataset needs ~5 GB)"}'

# --------------------------------------------------------------------------- 2. venv
step "2/5 Python environment ($VENV)"
# A venv without pip is broken (e.g. an earlier attempt failed because python3-venv was missing).
if [ -d "$VENV" ] && [ ! -x "$VENV/bin/pip" ]; then
  echo "Removing incomplete virtualenv at $VENV"
  rm -rf "$VENV"
fi
if [ ! -x "$VENV/bin/pip" ]; then
  if ! "$PYTHON" -c "import ensurepip" 2>/dev/null; then
    echo "python venv support missing; installing python${PYV}-venv (needs sudo)"
    sudo DEBIAN_FRONTEND=noninteractive apt-get update -qq \
      && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "python${PYV}-venv" \
      || die "Could not install python${PYV}-venv."
  fi
  "$PYTHON" -m venv "$VENV" || die "Could not create virtualenv at $VENV"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
REQ_HASH="$(cat requirements-tpu.txt requirements-base.txt | sha256sum | cut -c1-16)"
if [ "$(cat "$VENV/.req_hash" 2>/dev/null || true)" != "$REQ_HASH" ]; then
  python -m pip install --upgrade pip --disable-pip-version-check
  # CPU-only torch/torchvision first: the TPU backend comes from torch_xla, and the default
  # PyPI torch for Linux pulls ~3 GB of NVIDIA CUDA libraries that a TPU machine never uses.
  TORCH_PIN="$(grep -E '^torch==' requirements-tpu.txt)"
  TV_PIN="$(grep -E '^torchvision==' requirements-tpu.txt)"
  echo "Installing $TORCH_PIN $TV_PIN (CPU build, ~200 MB) ..."
  python -m pip install --disable-pip-version-check "$TORCH_PIN" "$TV_PIN" \
      --index-url https://download.pytorch.org/whl/cpu \
    || { echo "CPU wheel index unreachable; falling back to PyPI (large download)";
         python -m pip install --disable-pip-version-check "$TORCH_PIN" "$TV_PIN"; }
  echo "Installing torch_xla[tpu] and the remaining requirements ..."
  python -m pip install --disable-pip-version-check -r requirements-tpu.txt
  echo "$REQ_HASH" > "$VENV/.req_hash"
else
  echo "Requirements already installed."
fi
python -c "import torch, torchvision, torch_xla; print('torch', torch.__version__, '| torchvision', torchvision.__version__, '| torch_xla', torch_xla.__version__)"

# --------------------------------------------------------------------------- 3. dataset
step "3/5 Dataset -> $LOCAL_DATA (zip cache: $ZIP_CACHE)"
python -m src.data.download --dest "$LOCAL_DATA" --zip-cache "$ZIP_CACHE"

# --------------------------------------------------------------------------- 4. config
step "4/5 Writing configs/local.yaml and $ENV_FILE"
printf 'dataset_root: %s\n' "$LOCAL_DATA" > configs/local.yaml
cat > "$ENV_FILE" <<EOF
# Generated by scripts/tpu/setup.sh — run "source ~/dff_env.sh" in every new shell.
source "$VENV/bin/activate"
export PJRT_DEVICE=TPU                      # torch_xla runtime: use the TPU
export DFF_ROOT="$LOCAL_DATA"               # dataset on local disk (fast)
export DFF_OUTPUT_ROOT="$OUTPUT_ROOT"       # runs + checkpoints in the bucket (survive the session)
export DFF_USER="${DFF_USER:-${USER:-tpu}}"
cd "$PROJECT_DIR"
EOF
# shellcheck disable=SC1090
source "$ENV_FILE"
echo "Wrote $ENV_FILE"

# --------------------------------------------------------------------------- 5. checks
step "5/5 Verifying data and TPU"
python -m src.data.verify --dataset-root "$LOCAL_DATA"
if python -c "from src.device import resolve_device; print(resolve_device('tpu').describe())"; then
  echo "TPU detected."
else
  echo -e "\033[33mWARNING: TPU not detected. Training with --device tpu will fail; send the error above.\033[0m"
fi

step "Setup complete"
cat <<EOF
Next steps:
  source ~/dff_env.sh
  tmux new -s train                       # keeps training alive if your SSH connection drops
  bash scripts/tpu/run_phase2.sh --smoke  # ~minutes: checks the whole TPU path, prints epoch times
  bash scripts/tpu/run_phase2.sh          # all 6 Phase 2 configurations x 3 seeds (resumable)
Results: $OUTPUT_ROOT   (copy small files into the repo with scripts/tpu/collect_results.sh)
EOF
