#!/usr/bin/env bash
set -euo pipefail

# usage: ./run_yamls.sh cfg1.yaml cfg2.yaml ...
# Runs training for each given cfg file using fixed params

if [ "$#" -lt 1 ]; then
  echo "Usage: $0 <cfg1.yaml> [<cfg2.yaml> ...]"
  exit 1
fi

BASE_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$BASE_DIR"

DEFAULT_BATCH=16
DEFAULT_WORKERS=1
DEFAULT_EPOCHS=80 #100

for cfg in "$@"; do
  echo "========================"
  echo "Running training with: $cfg"
  if [ ! -f "$cfg" ]; then
    echo "ERROR: config file not found: $cfg" >&2
    exit 2
  fi

  echo "Command: python train.py --cfg_file $cfg --batch_size $DEFAULT_BATCH --workers $DEFAULT_WORKERS --epochs $DEFAULT_EPOCHS"
  python train.py --cfg_file "$cfg" --batch_size $DEFAULT_BATCH --workers $DEFAULT_WORKERS --epochs $DEFAULT_EPOCHS

  echo "Finished: $cfg"
done

echo "All runs completed."
