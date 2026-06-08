#!/usr/bin/env bash
set -euo pipefail

# usage: ./run_yamls_resume.sh cfg1.yaml cfg2.yaml ...
# Runs training for each given cfg file using fixed params.
# If training for a cfg crashes, the script will try to locate the last
# created train run directory (where the config file was copied by train.py)
# and resume using --resume_timestamp.

if [ "$#" -lt 1 ]; then
  echo "Usage: $0 <cfg1.yaml> [<cfg2.yaml> ...]"
  exit 1
fi

BASE_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$BASE_DIR"

DEFAULT_BATCH=8 #16
DEFAULT_WORKERS=1
DEFAULT_EPOCHS=80 #100
DEFAULT_SEED=1
DEFAULT_MAX_CKPT_SAVE_NUM=30
OUTPUT_ROOT="${OPENPCDET_OUTPUT_ROOT:-/media/nogu/SSD-PHPU3A/OpenPCDet/output}"
# Ensure Python's hash seed is set before launching python processes.
# If the user already exported PYTHONHASHSEED externally, keep it; otherwise set to DEFAULT_SEED.
export PYTHONHASHSEED=${PYTHONHASHSEED:-$DEFAULT_SEED}

MAX_RESUME_ATTEMPTS=3
SLEEP_BETWEEN_ATTEMPTS=60

for cfg in "$@"; do
  echo "========================"
  echo "Running training with: $cfg"
  if [ ! -f "$cfg" ]; then
    echo "ERROR: config file not found: $cfg" >&2
    exit 2
  fi

  CMD=(python train.py --cfg_file "$cfg" --batch_size $DEFAULT_BATCH --workers $DEFAULT_WORKERS --epochs $DEFAULT_EPOCHS --fix_random_seed --seed $DEFAULT_SEED --max_ckpt_save_num $DEFAULT_MAX_CKPT_SAVE_NUM)
  echo "Command: ${CMD[*]} (seed=$DEFAULT_SEED)"

  attempt=1
  while true; do
    if "${CMD[@]}"; then
      echo "Finished (clean) : $cfg"
      break
    else
      echo "Training process exited with error for $cfg (attempt $attempt)"

      if [ $attempt -ge $MAX_RESUME_ATTEMPTS ]; then
        echo "Reached max resume attempts ($MAX_RESUME_ATTEMPTS). Skipping to next cfg."
        break
      fi

      echo "Attempting to find last train run directory for this config to resume..."
      cfg_basename=$(basename "$cfg")
      cfg_no_ext="${cfg_basename%.*}"

      # find files named as the config basename without extension under output root and choose the latest
      resume_info=$(find "$OUTPUT_ROOT" -type d -name "$cfg_no_ext" -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -n 1 || true)
      if [ -z "$resume_info" ]; then
        echo "Could not find previous train directory containing $cfg_no_ext under $OUTPUT_ROOT." >&2
        echo "Cannot resume automatically. Exiting attempts for this config."
        break
      fi

      resume_file=$(echo "$resume_info" | awk '{ $1 = ""; sub(/^ +/, ""); print }')
      # resume_file here is the found directory (matching model name)
      found_dir="$resume_file"

      # Prefer timestamp from found_dir/default/train/<latest_dir>
      train_candidates_dir="$found_dir/default/train"
      if [ -d "$train_candidates_dir" ]; then
        latest_subdir=$(find "$train_candidates_dir" -maxdepth 1 -mindepth 1 -type d -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -n 1 || true)
        if [ -n "$latest_subdir" ]; then
          latest_subdir_path=$(echo "$latest_subdir" | awk '{ $1 = ""; sub(/^ +/, ""); print }')
          timestamp=$(basename "$latest_subdir_path")
          train_root="$train_candidates_dir/$timestamp"
        else
          echo "No run subdirectories found under $train_candidates_dir; falling back to parent directory name." >&2
          train_root="$found_dir"
          timestamp=$(basename "$train_root")
        fi
      else
        # Fallback: use the parent directory of the found path as before
        train_root=$(dirname "$resume_file")
        timestamp=$(basename "$train_root")
      fi

      if [ -z "$timestamp" ]; then
        echo "Failed to determine resume timestamp from $resume_file" >&2
        break
      fi

      echo "Found train root: $train_root. Resuming with timestamp: $timestamp"

      # build resume command
      RES_CMD=(python train.py --cfg_file "$cfg" --batch_size $DEFAULT_BATCH --workers $DEFAULT_WORKERS --epochs $DEFAULT_EPOCHS --fix_random_seed --seed $DEFAULT_SEED --resume_timestamp "$timestamp")
      echo "Resume Command: ${RES_CMD[*]} (seed=$DEFAULT_SEED)"

      if "${RES_CMD[@]}"; then
        echo "Resumed and finished successfully for $cfg"
        break
      else
        echo "Resume attempt $attempt failed for $cfg. Retrying after sleep..."
        attempt=$((attempt + 1))
        sleep $SLEEP_BETWEEN_ATTEMPTS
      fi
    fi
  done

done

echo "All runs completed."
