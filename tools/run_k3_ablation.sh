#!/bin/bash
set -e

# Base directory for OpenPCDet
BASE_DIR="/home/nogu/OpenPCDet"
cd "$BASE_DIR"

# Parameters
BATCH_SIZE=8
EPOCHS=80
WORKERS=1
OUTPUT_ROOT="${OPENPCDET_OUTPUT_ROOT:-/media/nogu/SSD-PHPU3A/OpenPCDet/output}"

# Configs to run
CONFIGS=(
    "cfgs/custom_models/master_thesis/proposed/ablation_split/voxel_rcnn_2inputs_split_2_3_non_comp_k3.yaml"
    "cfgs/custom_models/master_thesis/proposed/ablation_split/voxel_rcnn_2inputs_split_3_4_non_comp_k3.yaml"
    "cfgs/custom_models/master_thesis/proposed/ablation_split/voxel_rcnn_2inputs_split_2_3_ae025_int8_k3.yaml"
    "cfgs/custom_models/master_thesis/proposed/ablation_split/voxel_rcnn_2inputs_split_3_4_ae025_int8_k3.yaml"
)

echo "============================================"
echo "K3 Ablation Experiments (Split 2-3 & 3-4)"
echo "Batch Size: $BATCH_SIZE"
echo "Epochs: $EPOCHS"
echo "============================================"

# Log directories
LOG_DIR="${OUTPUT_ROOT}/ablation_k3_logs"
mkdir -p "$LOG_DIR"

for cfg in "${CONFIGS[@]}"; do
    echo "=========================================================="
    echo "Starting evaluation for config:"
    echo "  $cfg"
    echo "=========================================================="
    
    # 実行ログファイル名
    log_name=$(basename "$cfg" .yaml)_$(date +%Y%m%d%H%M%S).log
    
    # 学習の実行 (eval は train.py 内部で自動実行される想定)
    python tools/train.py \
        --cfg_file "tools/$cfg" \
        --batch_size $BATCH_SIZE \
        --workers $WORKERS \
        --epochs $EPOCHS 2>&1 | tee "$LOG_DIR/$log_name"
    
    echo "Finished training for $cfg"
    echo ""
done

echo "============================================"
echo "All K3 ablation experiments completed!"
echo "============================================"
