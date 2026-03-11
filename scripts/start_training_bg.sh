#!/usr/bin/env bash
set -euo pipefail

mkdir -p logs
. .venv/bin/activate

export PYTHONPATH=src
nohup python src/run_fedbkdms.py --config configs/fedbkdms.yaml > logs/train_$(date +%Y%m%d_%H%M%S).log 2>&1 &
PID=$!
echo "$PID" > logs/train.pid
echo "Training started in background. PID=$PID"
