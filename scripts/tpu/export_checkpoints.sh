#!/usr/bin/env bash
# Package every finished run's checkpoint (+ its config.yaml and metrics.json) into ONE archive in
# the group bucket, so it can be copied off the TPU machine before the course deletes /mnt/group.
#
#   source ~/dff_env.sh
#   bash scripts/tpu/export_checkpoints.sh
#
# Writes /mnt/group/exports/checkpoints_<date>.tar (+ .sha256) with paths relative to the outputs
# folder, e.g. baseline_faceswap/<run>/checkpoints/best.pt. To restore on any machine:
#   tar -xf checkpoints_<date>.tar -C <repo>/outputs        (checkpoints are gitignored)
# Then e.g.  python -m src.evaluate --run outputs/baseline_faceswap/<run>
set -euo pipefail
OUT="${DFF_OUTPUT_ROOT:?Run 'source ~/dff_env.sh' first.}"
DEST="${EXPORT_DIR:-$(dirname "$OUT")/exports}"
mkdir -p "$DEST"
ARCHIVE="$DEST/checkpoints_$(date +%Y%m%d).tar"

cd "$OUT"
# Finished runs only (metrics.json present) of the real experiments (no smoke/repro tests).
LIST="$(mktemp)"
for m in baseline_*/*/metrics.json augment_*/*/metrics.json; do
  [ -f "$m" ] || continue
  run="$(dirname "$m")"
  [ -f "$run/checkpoints/best.pt" ] || { echo "WARNING: no checkpoint in $run"; continue; }
  printf '%s\n' "$run/checkpoints/best.pt" "$run/config.yaml" "$run/metrics.json" >> "$LIST"
done
N=$(grep -c 'best.pt' "$LIST" || true)
[ "$N" -gt 0 ] || { echo "No finished runs with checkpoints under $OUT"; exit 1; }

echo "Packing $N checkpoints from $OUT ..."
tar -cf "$ARCHIVE" -T "$LIST"
rm -f "$LIST"
( cd "$DEST" && sha256sum "$(basename "$ARCHIVE")" > "$(basename "$ARCHIVE").sha256" )
SIZE=$(du -h "$ARCHIVE" | cut -f1)
echo
echo "Wrote $ARCHIVE  ($N checkpoints, $SIZE)"
echo "Per experiment:"; tar -tf "$ARCHIVE" | grep best.pt | cut -d/ -f1 | sort | uniq -c
cat <<EOF

Copy it to your laptop — run this ON YOUR LAPTOP (PowerShell), not here, using the same
host name you ssh to (ece661-..., see 'ece661 compute list'):
  scp <ece661-host>:$ARCHIVE .
  scp <ece661-host>:$ARCHIVE.sha256 .
Check it arrived intact (PowerShell):  Get-FileHash $(basename "$ARCHIVE") -Algorithm SHA256
  must equal: $(cut -d' ' -f1 "$ARCHIVE.sha256")
Then upload the .tar to your group's shared drive.
EOF
