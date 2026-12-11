#!/usr/bin/env bash
# Deploy to a Hugging Face Docker Space.
#   hf auth login                       (once, with a token that has WRITE access)
#   bash scripts/deploy_hf.sh <hf-username>/drone-security-analyst
set -euo pipefail
REPO="${1:?usage: bash scripts/deploy_hf.sh <hf-username>/<space-name>}"
cd "$(dirname "$0")/.."

for f in data/demo.db data/annotated/emergency.mp4 data/clips_hd/parking_emergency.mp4; do
  [ -e "$f" ] || echo "WARNING: $f missing (run build_demo.py / render_annotated.py first)"
done

STAGE="$(mktemp -d)/space"
mkdir -p "$STAGE/data"
cp -R agent app config scripts tests .streamlit Dockerfile requirements.txt packages.txt "$STAGE/"
cp deploy/README_space.md "$STAGE/README.md"
for d in demo.db clips_hd annotated snapshots tracks; do
  [ -e "data/$d" ] && cp -R "data/$d" "$STAGE/data/"
done
find "$STAGE" -name "__pycache__" -prune -exec rm -rf {} +
echo "Uploading $(du -sh "$STAGE" | cut -f1) from $STAGE"

hf repos create "$REPO" --type space --sdk docker --public --exist-ok
hf upload "$REPO" "$STAGE" . --type space --commit-message "Deploy drone security analyst"
echo
echo "Done. Build logs + app: https://huggingface.co/spaces/$REPO"
