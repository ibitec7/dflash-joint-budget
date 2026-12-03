#!/usr/bin/env bash
set -u
source "$HOME/dflash_env.sh"
cd "$REPO"
timeout 2400 "$PY" experiments/standalone/run_accept.py --bench math500 --prompt-mode raw \
  --prompts 32 --blocks 16,8 --ar-len 128 --max-new 48 --drafter-drop-layer 0 \
  --out experiments/standalone/accept_prune0.json > "$HOME/drop0_full.log" 2>&1
echo "PY-RC=$?" >> "$HOME/drop0_markers.log"
grep -E "^(PRUNE|TAU|REFERENCE|WROTE|Traceback)" "$HOME/drop0_full.log" >> "$HOME/drop0_markers.log" 2>&1
tail -5 "$HOME/drop0_full.log" >> "$HOME/drop0_markers.log" 2>&1
echo DONE >> "$HOME/drop0_markers.log"
