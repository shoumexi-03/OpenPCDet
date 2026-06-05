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

def measure_pickle_size(batch_dict, keys):
    send_dict = {}
    for key in keys:
        if key in batch_dict:
            send_dict[key] = batch_dict[key]
    
    data_pkl = pickle.dumps(send_dict, protocol=5)
    return len(data_pkl)

def measure_single_split(cfg_file, num_samples, logger):
    logger.info(f'=== 計測開始 ===')
    logger.info(f'設定ファイル: {cfg_file}')
    
    cfg_from_yaml_file(cfg_file, cfg)
    
    test_set, test_loader, _ = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        batch_size=1,
        dist=False,
        workers=1,
        logger=logger,
        training=False
    )
    
    # 提案手法のアーキテクチャ全体をビルドするが、エッジ部分のみ実行するよう工夫
    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=test_set)
    model.cuda()
    model.eval()
    for m in model.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.train()
    
    # split_pointを判定
    split_point = 1
    if 'split_2_3' in cfg_file: split_point = 2
    if 'split_3_4' in cfg_file: split_point = 3

    # 送信するキー
    target_keys = [
        f'x_conv{split_point}_points_1',
        f'x_conv{split_point}_points_2',
        'batch_size'
    ]
    
    # エッジ側処理モジュールを特定 (VFE, BACKBONE_FIRST, COMPRESSION)
    edge_modules = []
    for cur_module in model.module_list:
        edge_modules.append(cur_module)
        if cur_module.__class__.__name__ == 'Encoder_Quantization':
            break

    results = []
    
    with torch.no_grad():
        for i, batch_dict in enumerate(test_loader):
            if i >= num_samples:
                break
            
            from pcdet.models import load_data_to_gpu
            load_data_to_gpu(batch_dict)
            
            for cur_module in edge_modules:
                batch_dict = cur_module(batch_dict)
            
            # cpu dict作成
            cpu_batch_dict = {}
            for key in target_keys:
                if key in batch_dict:
                    cpu_batch_dict[key] = batch_dict[key]
            
            pickle_size = measure_pickle_size(cpu_batch_dict, target_keys)
            
            # 生のポイント数などは圧縮後のため取得しづらいが、spatial_shape等を記録
            info = cpu_batch_dict.get(f'x_conv{split_point}_points_1', {})
            features_shape = info.get('features_shape', (0,0))
            
            result = {
                'split_point': split_point,
                'split_name': f'conv{split_point}|conv{split_point+1}',
                'sample_index': i,
                'num_points_1': features_shape[0],
                'feature_channels': features_shape[1],
                'precision': info.get('precision', 'unknown'),
                'pickle_bytes': pickle_size,
            }
            results.append(result)
            
            if (i + 1) % 10 == 0 or i == 0:
                logger.info(
                    f'  サンプル {i+1}/{num_samples}: '
                    f'ポイント数1={features_shape[0]}, '
                    f'チャネル数={features_shape[1]}, '
                    f'pickle={pickle_size/1024:.1f}KB'
                )
    
    if results:
        pkl_sizes = [r['pickle_bytes'] for r in results]
        logger.info(f'\n--- 統計 ---')
        logger.info(f'  サンプル数: {len(results)}')
        logger.info(f'  pickleサイズ: 平均={np.mean(pkl_sizes)/1024:.1f}KB, 最小={np.min(pkl_sizes)/1024:.1f}KB, 最大={np.max(pkl_sizes)/1024:.1f}KB')
    
    return results

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg_file', type=str, required=True)
    parser.add_argument('--num_samples', type=int, default=10)
    parser.add_argument('--output', type=str, default='transfer_size_results.csv')
    args = parser.parse_args()
    
    log_file = Path('transfer_size_measurement.log')
    logger = common_utils.create_logger(log_file)
    
    results = measure_single_split(args.cfg_file, args.num_samples, logger)
    
    if results:
        fieldnames = [
            'split_point', 'split_name', 'sample_index',
            'num_points_1', 'feature_channels', 'precision',
            'pickle_bytes'
        ]
        with open(args.output, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)
        logger.info(f'\n結果をCSVに出力しました: {args.output}')

if __name__ == '__main__':
    main()
