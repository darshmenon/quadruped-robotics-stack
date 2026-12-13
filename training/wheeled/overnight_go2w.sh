#!/bin/bash
# Overnight, one heavy job at a time: Go2-W goal PPO (longer), eval is printed by the trainer, then GIF, then walk+reach on 30 episodes.
cd "$(dirname "$0")/../.." || exit 1
echo "$(date) train go2w c (1.5M steps) load: $(uptime)"
nice -n 10 /usr/bin/python3 training/wheeled/train_go2w_goal.py --steps 1500000 --tag c || exit 1
echo "$(date) record go2w"
nice -n 10 /usr/bin/python3 training/wheeled/record_go2w_goal.py --tag c --episodes 4
echo "$(date) walk+reach seed12, 30 episodes"
GO2_TROT_PRIOR=1 GO2_WIDE_CMD=1 nice -n 10 /usr/bin/python3 training/compose_walk_reach.py --tag hold_seed12 --vx 0.4 --episodes 30 2>&1 | grep -E "^ep|SUMMARY"
echo "$(date) finished"
