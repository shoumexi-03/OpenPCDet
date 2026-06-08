#!/usr/bin/env bash
set -euo pipefail

# ============================================================================
# 分割点アブレーション分析 一括/個別実行スクリプト (提案手法用)
# ============================================================================
#
# 使用方法:
#   # 全分割点を一括実行（学習 + 転送サイズ計測）
#   ./run_split_ablation.sh --all
#
#   # 特定の分割点のみ実行
#   ./run_split_ablation.sh --split 1_2
#
#   # 転送サイズ計測のみ実行 (※提案手法は単一モデルでの実行が推奨されます)
#   ./run_split_ablation.sh --measure-only
#
#   # 学習のみ実行
#   ./run_split_ablation.sh --train-only --split 2_3
#
# ============================================================================

BASE_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$BASE_DIR"

# --- デフォルト設定 ---
DEFAULT_BATCH=8
DEFAULT_WORKERS=1
DEFAULT_EPOCHS=80
NUM_MEASURE_SAMPLES=50
OUTPUT_ROOT="${OPENPCDET_OUTPUT_ROOT:-/media/nogu/SSD-PHPU3A/OpenPCDet/output}"

declare -A CFGS
CFGS["1_2"]="cfgs/custom_models/master_thesis/proposed/ablation_split/voxel_rcnn_2inputs_split_1_2.yaml"
CFGS["2_3"]="cfgs/custom_models/master_thesis/proposed/ablation_split/voxel_rcnn_2inputs_split_2_3.yaml"
CFGS["3_4"]="cfgs/custom_models/master_thesis/proposed/ablation_split/voxel_rcnn_2inputs_split_3_4.yaml"

# --- 引数解析 ---
RUN_ALL=false
SPLITS=()
MEASURE_ONLY=false
TRAIN_ONLY=false
BATCH_SIZE=$DEFAULT_BATCH
WORKERS=$DEFAULT_WORKERS
EPOCHS=$DEFAULT_EPOCHS

usage() {
    echo "使用方法: $0 [オプション]"
    echo ""
    echo "オプション:"
    echo "  --all              全分割点（1_2, 2_3, 3_4）を実行"
    echo "  --split <SPLIT>    特定の分割点を指定（1_2, 2_3, 3_4）。複数回指定可"
    echo "  --measure-only     転送サイズ計測のみ実行（学習スキップ）"
    echo "  --train-only       学習のみ実行（転送サイズ計測スキップ）"
    echo "  --batch_size <N>   バッチサイズ（デフォルト: $DEFAULT_BATCH）"
    echo "  --workers <N>      DataLoaderワーカー数（デフォルト: $DEFAULT_WORKERS）"
    echo "  --epochs <N>       学習エポック数（デフォルト: $DEFAULT_EPOCHS）"
    echo "  --measure_samples <N>  転送サイズ計測サンプル数（デフォルト: $NUM_MEASURE_SAMPLES）"
    echo "  -h, --help         このヘルプを表示"
    exit 0
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --all) RUN_ALL=true; shift ;;
        --split) SPLITS+=("$2"); shift 2 ;;
        --measure-only) MEASURE_ONLY=true; shift ;;
        --train-only) TRAIN_ONLY=true; shift ;;
        --batch_size) BATCH_SIZE="$2"; shift 2 ;;
        --workers) WORKERS="$2"; shift 2 ;;
        --epochs) EPOCHS="$2"; shift 2 ;;
        --measure_samples) NUM_MEASURE_SAMPLES="$2"; shift 2 ;;
        -h|--help) usage ;;
        *) echo "不明なオプション: $1" >&2; usage ;;
    esac
done

if $RUN_ALL; then
    SPLITS=("1_2" "2_3" "3_4")
elif [ ${#SPLITS[@]} -eq 0 ]; then
    SPLITS=("1_2" "2_3" "3_4")
    RUN_ALL=true
fi

if $MEASURE_ONLY && $TRAIN_ONLY; then
    echo "エラー: --measure-only と --train-only は同時に指定できません" >&2
    exit 1
fi

echo "============================================"
echo "分割点アブレーション分析 (提案手法: Encoder Quantization)"
echo "============================================"
echo "対象分割点: ${SPLITS[*]}"
echo "バッチサイズ: $BATCH_SIZE"
echo "エポック数: $EPOCHS"
echo "ワーカー数: $WORKERS"
echo "============================================"

for sp in "${SPLITS[@]}"; do
    CFG_FILE="${CFGS[$sp]}"
    
    echo ""
    echo "########################################"
    echo "# 分割点: $sp"
    echo "# 設定ファイル: $CFG_FILE"
    echo "########################################"
    
    if [ ! -f "$CFG_FILE" ]; then
        echo "エラー: 設定ファイルが見つかりません: $CFG_FILE" >&2
        exit 2
    fi
    
    # --- 学習フェーズ ---
    if ! $MEASURE_ONLY; then
        echo "========================"
        echo "学習を開始 ($sp)"
        echo "========================"
        echo "コマンド: python train.py --cfg_file $CFG_FILE --batch_size $BATCH_SIZE --workers $WORKERS --epochs $EPOCHS"
        python train.py --cfg_file "$CFG_FILE" --batch_size "$BATCH_SIZE" --workers "$WORKERS" --epochs "$EPOCHS"
    fi
    
    # --- 計測フェーズ ---
    if ! $TRAIN_ONLY; then
        OUTPUT_DIR="${OUTPUT_ROOT}/ablation_results"
        mkdir -p "$OUTPUT_DIR"
        TIMESTAMP=$(date +%Y%m%d%H%M%S)
        OUTPUT_FILE="${OUTPUT_DIR}/transfer_size_split_${sp}_${TIMESTAMP}.csv"
        
        echo "========================"
        echo "転送サイズ計測を開始 ($sp)"
        echo "========================"
        echo "コマンド: python measure_proposed_transfer_size.py --cfg_file $CFG_FILE --num_samples $NUM_MEASURE_SAMPLES --output $OUTPUT_FILE"
        python measure_proposed_transfer_size.py --cfg_file "$CFG_FILE" --num_samples "$NUM_MEASURE_SAMPLES" --output "$OUTPUT_FILE"
        echo "結果: $OUTPUT_FILE"
    fi
done

echo ""
echo "============================================"
echo "全処理が完了しました"
echo "============================================"
