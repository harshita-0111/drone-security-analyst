#!/usr/bin/env bash
# Push this project to a new public GitHub repo (needs GitHub CLI: brew install gh; gh auth login)
#   bash scripts/push_github.sh drone-security-analyst
set -euo pipefail
NAME="${1:-drone-security-analyst}"
cd "$(dirname "$0")/.."
for f in data/demo.db data/annotated/emergency.mp4 data/clips_hd/parking_emergency.mp4; do
  [ -e "$f" ] || echo "WARNING: $f missing (run build_demo.py and render_annotated.py first)"
done
[ -d .git ] || git init -q -b main
git add -A
git commit -qm "Drone security analyst agent" || echo "(nothing new to commit)"
if ! git remote get-url origin >/dev/null 2>&1; then
  gh repo create "$NAME" --public --source . --remote origin --push
else
  git push -u origin main
fi
echo "Repo: $(gh repo view --json url -q .url)"
