#!/bin/bash
# train Go2-W goal PPO with a tag, then record 4 episodes. Usage: run_tag.sh TAG STEPS [SEED]
cd "$(dirname "$0")/../.." || exit 1
nice -n 10 /usr/bin/python3 training/wheeled/train_go2w_goal.py --steps "$2" --tag "$1" --seed "${3:-3}" || exit 1
nice -n 10 /usr/bin/python3 training/wheeled/record_go2w_goal.py --tag "$1" --episodes 4
echo "$(date) finished"
