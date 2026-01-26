#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage: schedule_python.sh (--at "YYYY-MM-DD HH:MM[:SS]" | --in Nh|Nm|Ns) -- python_command [args...]

Examples:
  schedule_python.sh --at "2026-01-25 08:00" -- python3 train.py --cfg cfgs/xxx.yaml
  schedule_python.sh --in 2h -- python3 train.py --cfg cfgs/xxx.yaml
  schedule_python.sh --in 30m -- python3 -u demo.py

Options:
  --at    Absolute time to run the command (interpreted by GNU `date`).
  --in    Relative wait time. Suffix with h (hours), m (minutes) or s (seconds).
  --help  Show this help and exit.

Notes:
  - Put `--` before the command to separate options from the command.
  - If the target time is in the past the command runs immediately.
EOF
}

# --- Defaults (edit these) ---
# Set one of DEFAULT_AT or DEFAULT_IN (or both). If both empty, at least
# one of --at or --in must be provided on the command line.
DEFAULT_AT=""
DEFAULT_IN="2h"
# Default command to run when no command is given as arguments. Edit as needed.
DEFAULT_CMD=(python train.py --cfg_file cfgs/custom_models/master_thesis/voxel_rcnn_car_points1.yaml --batch_size 8 --workers 1 --epochs 80 --fix_random_seed --seed 1)
# -----------------------------

AT=""
IN=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --at)
      shift
      AT="$1"
      shift
      ;;
    --in|--after)
      shift
      IN="$1"
      shift
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    --)
      shift
      break
      ;;
    -*)
      echo "Unknown option: $1" >&2
      usage
      exit 1
      ;;
    *)
      break
      ;;
  esac
done


# If user didn't pass --at/--in, use the defaults from above
if [[ -z "$AT" && -z "$IN" ]]; then
  AT="$DEFAULT_AT"
  IN="$DEFAULT_IN"
fi

# If no command provided on the CLI, fall back to DEFAULT_CMD
if [[ $# -lt 1 ]]; then
  if [[ ${#DEFAULT_CMD[@]} -eq 0 ]]; then
    echo "No command specified and no DEFAULT_CMD set." >&2
    usage
    exit 1
  fi
  cmd=("${DEFAULT_CMD[@]}")
else
  cmd=("$@")
fi

if [[ -n "$AT" ]]; then
  if ! target=$(date -d "$AT" +%s 2>/dev/null); then
    echo "Invalid date format: $AT" >&2
    exit 2
  fi
  now=$(date +%s)
  sleep_sec=$((target - now))
  if (( sleep_sec <= 0 )); then
    echo "指定時刻は過去です。直ちに実行します。"
  else
    echo "指定時刻まで待機: ${sleep_sec}秒"
    sleep "$sleep_sec"
  fi
elif [[ -n "$IN" ]]; then
  if [[ "$IN" =~ ^([0-9]+)([hms]?)$ ]]; then
    num=${BASH_REMATCH[1]}
    unit=${BASH_REMATCH[2]}
    case "$unit" in
      h|"") secs=$((num * 3600)) ;;
      m) secs=$((num * 60)) ;;
      s) secs=$num ;;
      *) echo "Invalid time unit in --in" >&2; exit 2 ;;
    esac
    echo "待機: ${secs}秒"
    sleep "$secs"
  else
    echo "Invalid --in format. Use like 2h, 30m, 45s" >&2
    usage
    exit 2
  fi
else
  echo "Either --at or --in must be provided." >&2
  usage
  exit 1
fi

echo "実行コマンド: ${cmd[*]}"
exec "${cmd[@]}"
