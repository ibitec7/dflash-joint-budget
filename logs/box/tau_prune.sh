#!/usr/bin/env bash
set -u
source "$HOME/dflash_env.sh"
cd "$REPO"
for L in 4 2 0; do
  echo "=== drop=$L ==="
  timeout 2400 "$PY" experiments/standalone/run_accept.py --bench math500 --prompt-mode raw \
    --prompts 32 --blocks 16,8 --ar-len 128 --max-new 48 --drafter-drop-layer "$L" \
    --out "experiments/standalone/accept_prune${L}.json" 2>&1 | grep -E "^(PRUNE|TAU|REFERENCE|WROTE)"
  echo "rc_L${L}=$?"
done
echo TAU-PRUNE-DONE
