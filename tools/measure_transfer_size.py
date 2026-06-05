"""分割点ごとの転送データサイズを計測するスクリプト

各分割点（conv1|conv2, conv2|conv3, conv3|conv4）におけるエッジ→サーバ間の
転送データサイズを計測し、CSV形式で出力する。

使用例:
    # 全分割点を計測（デフォルト10サンプル）
    python measure_transfer_size.py --split_point all

    # 特定の分割点のみ計測
    python measure_transfer_size.py --split_point 1

    # サンプル数を指定
    python measure_transfer_size.py --split_point all --num_samples 50

    # 出力CSVファイルを指定
    python measure_transfer_size.py --split_point all --output results.csv
"""

import _init_path
import argparse
import csv
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import build_dataloader
from pcdet.models import build_network
from pcdet.utils import common_utils

import warnings
from numba.core.errors import NumbaDeprecationWarning, NumbaPerformanceWarning
warnings.filterwarnings("ignore", category=NumbaDeprecationWarning)
warnings.filterwarnings("ignore", category=NumbaPerformanceWarning)


# 各分割点に対応するエッジ側YAML設定ファイルのパス
SPLIT_CONFIGS = {
    1: 'cfgs/custom_models/voxel_rcnn_SC/voxel_rcnn_split_1_2_edge.yaml',
    2: 'cfgs/custom_models/voxel_rcnn_SC/voxel_rcnn_split_2_3_edge.yaml',
    3: 'cfgs/custom_models/voxel_rcnn_SC/voxel_rcnn_split_3_4_edge.yaml',
}

# 各分割点でエッジ側が出力するテンソルのキー名
SPLIT_OUTPUT_KEYS = {
    1: 'x_conv1',  # conv1の後で分割 → x_conv1を転送
    2: 'x_conv2',  # conv2の後で分割 → x_conv2を転送
    3: 'x_conv3',  # conv3の後で分割 → x_conv3を転送
}

# 転送対象のバッチ情報キー（実際のデモ通信コードに基づく）
SPLIT_ELEMENTS = {
    1: ['x_conv1', 'batch_size'],
    2: ['x_conv2', 'batch_size'],
    3: ['x_conv3', 'batch_size'],
}


def measure_sparse_tensor_size(sp_tensor):
    """スパーステンソルのデータサイズをバイト単位で計測する

    Args:
        sp_tensor: spconv.SparseConvTensor
    
    Returns:
        dict: features_bytes, indices_bytes, total_bytesなど
    """
    features = sp_tensor.features
    indices = sp_tensor.indices

    features_bytes = features.numel() * features.element_size()
    indices_bytes = indices.numel() * indices.element_size()

    return {
        'num_points': features.shape[0],
        'feature_channels': features.shape[1],
        'features_bytes': features_bytes,
        'indices_bytes': indices_bytes,
        'total_raw_bytes': features_bytes + indices_bytes,
        'spatial_shape': list(sp_tensor.spatial_shape),
    }


def measure_pickle_size(batch_dict, split_point):
    """pickle (protocol 5) シリアライズ後の実際の転送サイズを計測する

    Args:
        batch_dict: エッジ側のforward出力
        split_point: 分割点番号 (1, 2, 3)
    
    Returns:
        int: pickleシリアライズ後のバイト数
    """
    send_dict = {}
    for key in SPLIT_ELEMENTS[split_point]:
        send_dict[key] = batch_dict[key]
    
    data_pkl = pickle.dumps(send_dict, protocol=5)
    return len(data_pkl)


def measure_single_split(split_point, num_samples, logger):
    """指定した分割点の転送データサイズを計測する

    Args:
        split_point: 分割点番号 (1, 2, 3)
        num_samples: 計測するサンプル数
        logger: ロガー
    
    Returns:
        list[dict]: 各サンプルの計測結果のリスト
    """
    cfg_file = SPLIT_CONFIGS[split_point]
    output_key = SPLIT_OUTPUT_KEYS[split_point]
    
    logger.info(f'=== 分割点 {split_point} (conv{split_point}|conv{split_point+1}) の計測開始 ===')
    logger.info(f'設定ファイル: {cfg_file}')
    logger.info(f'転送テンソルキー: {output_key}')
    
    # 設定の読み込み
    cfg_from_yaml_file(cfg_file, cfg)
    
    # データローダーの作成
    test_set, test_loader, _ = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        batch_size=1,  # サンプルごとに計測するためバッチサイズ1
        dist=False,
        workers=1,
        logger=logger,
        training=False
    )
    
    # エッジ側モデルの構築
    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=test_set)
    model.cuda()
    model.eval()
    for m in model.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.train()
    results = []
    
    with torch.no_grad():
        for i, batch_dict in enumerate(test_loader):
            if i >= num_samples:
                break
            
            # batch_dictのテンソルをGPUに転送
            for key, val in batch_dict.items():
                if isinstance(val, torch.Tensor):
                    batch_dict[key] = val.cuda()
            
            # エッジ側のforward実行
            for cur_module in model.module_list:
                batch_dict = cur_module(batch_dict)
            
            # スパーステンソルのサイズ計測
            sp_tensor = batch_dict[output_key]
            tensor_info = measure_sparse_tensor_size(sp_tensor)
            
            # pickleシリアライズ後のサイズ計測（CPU上で行う）
            cpu_batch_dict = {}
            for key in SPLIT_ELEMENTS[split_point]:
                if key == 'batch_size':
                    cpu_batch_dict[key] = batch_dict[key]
                else:
                    # SparseConvTensor をCPUに移す
                    sp = batch_dict[key]
                    from pcdet.utils.spconv_utils import spconv
                    cpu_sp = spconv.SparseConvTensor(
                        features=sp.features.cpu(),
                        indices=sp.indices.cpu(),
                        spatial_shape=sp.spatial_shape,
                        batch_size=sp.batch_size
                    )
                    cpu_batch_dict[key] = cpu_sp
            
            pickle_size = measure_pickle_size(cpu_batch_dict, split_point)
            
            result = {
                'split_point': split_point,
                'split_name': f'conv{split_point}|conv{split_point+1}',
                'sample_index': i,
                'num_points': tensor_info['num_points'],
                'feature_channels': tensor_info['feature_channels'],
                'features_bytes': tensor_info['features_bytes'],
                'indices_bytes': tensor_info['indices_bytes'],
                'total_raw_bytes': tensor_info['total_raw_bytes'],
                'pickle_bytes': pickle_size,
                'spatial_shape': str(tensor_info['spatial_shape']),
            }
            results.append(result)
            
            if (i + 1) % 10 == 0 or i == 0:
                logger.info(
                    f'  サンプル {i+1}/{num_samples}: '
                    f'ポイント数={tensor_info["num_points"]}, '
                    f'チャネル数={tensor_info["feature_channels"]}, '
                    f'生データ={tensor_info["total_raw_bytes"]/1024:.1f}KB, '
                    f'pickle={pickle_size/1024:.1f}KB'
                )
    
    # 統計情報の出力
    if results:
        raw_sizes = [r['total_raw_bytes'] for r in results]
        pkl_sizes = [r['pickle_bytes'] for r in results]
        num_pts = [r['num_points'] for r in results]
        
        logger.info(f'\n--- 分割点 {split_point} (conv{split_point}|conv{split_point+1}) 統計 ---')
        logger.info(f'  サンプル数: {len(results)}')
        logger.info(f'  ポイント数: 平均={np.mean(num_pts):.0f}, 最小={np.min(num_pts)}, 最大={np.max(num_pts)}')
        logger.info(f'  生データサイズ: 平均={np.mean(raw_sizes)/1024:.1f}KB, 最小={np.min(raw_sizes)/1024:.1f}KB, 最大={np.max(raw_sizes)/1024:.1f}KB')
        logger.info(f'  pickleサイズ: 平均={np.mean(pkl_sizes)/1024:.1f}KB, 最小={np.min(pkl_sizes)/1024:.1f}KB, 最大={np.max(pkl_sizes)/1024:.1f}KB')
    
    return results


def main():
    parser = argparse.ArgumentParser(description='分割点ごとの転送データサイズ計測')
    parser.add_argument('--split_point', type=str, default='all',
                        help='計測する分割点を指定。1, 2, 3 のいずれか、または "all" で全分割点を計測')
    parser.add_argument('--num_samples', type=int, default=10,
                        help='各分割点で計測するサンプル数（デフォルト: 10）')
    parser.add_argument('--output', type=str, default='transfer_size_results.csv',
                        help='結果出力CSVファイルのパス（デフォルト: transfer_size_results.csv）')
    
    args = parser.parse_args()
    
    # ロガーの作成
    log_file = Path('transfer_size_measurement.log')
    logger = common_utils.create_logger(log_file)
    
    logger.info('====================================')
    logger.info('転送データサイズ計測を開始します')
    logger.info(f'分割点: {args.split_point}')
    logger.info(f'サンプル数: {args.num_samples}')
    logger.info(f'出力ファイル: {args.output}')
    logger.info('====================================')
    
    # 計測対象の分割点を決定
    if args.split_point == 'all':
        split_points = [1, 2, 3]
    else:
        split_points = [int(args.split_point)]
        if split_points[0] not in [1, 2, 3]:
            logger.error(f'無効な分割点: {args.split_point}。1, 2, 3 のいずれかを指定してください。')
            sys.exit(1)
    
    all_results = []
    
    for sp in split_points:
        results = measure_single_split(sp, args.num_samples, logger)
        all_results.extend(results)
    
    # CSV出力
    if all_results:
        fieldnames = [
            'split_point', 'split_name', 'sample_index',
            'num_points', 'feature_channels',
            'features_bytes', 'indices_bytes', 'total_raw_bytes',
            'pickle_bytes', 'spatial_shape'
        ]
        
        with open(args.output, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_results)
        
        logger.info(f'\n結果をCSVに出力しました: {args.output}')
    
    # サマリーテーブルの出力
    logger.info('\n' + '=' * 80)
    logger.info('サマリーテーブル')
    logger.info('=' * 80)
    logger.info(f'{"分割点":<20} {"チャネル":<10} {"平均ポイント数":<15} {"平均生データ(KB)":<18} {"平均pickle(KB)":<18}')
    logger.info('-' * 80)
    
    for sp in split_points:
        sp_results = [r for r in all_results if r['split_point'] == sp]
        if sp_results:
            avg_pts = np.mean([r['num_points'] for r in sp_results])
            avg_raw = np.mean([r['total_raw_bytes'] for r in sp_results]) / 1024
            avg_pkl = np.mean([r['pickle_bytes'] for r in sp_results]) / 1024
            ch = sp_results[0]['feature_channels']
            logger.info(f'conv{sp}|conv{sp+1:<13} {ch:<10} {avg_pts:<15.0f} {avg_raw:<18.1f} {avg_pkl:<18.1f}')
    
    logger.info('=' * 80)


if __name__ == '__main__':
    main()
