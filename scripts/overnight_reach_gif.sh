#!/bin/bash
# Overnight: train the legs-held arm reach policy on a second seed, then record the GIF from it.
# Usage: nohup scripts/overnight_reach_gif.sh [steps] [seed] > docs/overnight_logs/reach_overnight.log 2>&1 &
cd "$(dirname "$0")/.." || exit 1
STEPS=${1:-600000}; SEED=${2:-12}; TAG=hold_seed${SEED}
export GO2_HOLD_LEGS=1 GO2_REACH_DELTA=1
echo "$(date) train tag=$TAG steps=$STEPS load: $(uptime)"
nice -n 19 /usr/bin/python3 training/reach_smoke.py --curriculum --level 0.5 --steps "$STEPS" --seed "$SEED" --tag "$TAG" || exit 1
echo "$(date) record"
nice -n 19 /usr/bin/python3 training/record_reach.py --tag "$TAG" --episodes 4
echo "$(date) finished"
