import argparse
import glob
from pathlib import Path
import numpy as np
import pandas as pd
import time
import open3d
from visual_utils import open3d_vis_utils as V
from sklearn.metrics import precision_recall_curve, average_precision_score

OPEN3D_FLAG = True
# try:
    # import open3d
    # from visual_utils import open3d_vis_utils as V
    # OPEN3D_FLAG = True
# except:
#     import mayavi.mlab as mlab
#     from visual_utils import visualize_utils as V
#     OPEN3D_FLAG = False

import numpy as np
import torch
import os
import csv

from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import DatasetTemplate
from pcdet.models import build_network, load_data_to_gpu
from pcdet.utils import common_utils


class DemoDataset(DatasetTemplate):
    def __init__(self, dataset_cfg, class_names, training=True, root_path=None, logger=None, ext='.bin'):
        """
        Args:
            root_path:
            dataset_cfg:
            class_names:
            training:
            logger:
        """
        super().__init__(
            dataset_cfg=dataset_cfg, class_names=class_names, training=training, root_path=root_path, logger=logger
        )
        self.root_path = root_path
        self.ext = ext
        data_file_list = glob.glob(str(root_path / f'*{self.ext}')) if self.root_path.is_dir() else [self.root_path]

        data_file_list.sort()
        self.sample_file_list = data_file_list

    def __len__(self):
        return len(self.sample_file_list)

    def __getitem__(self, index):
        if self.ext == '.bin':
            # points = np.fromfile(self.sample_file_list[index], dtype=np.float32).reshape(-1, 4)
            # print(f"points_1: {self.sample_file_list[index]}")
            points_1 = np.fromfile(self.sample_file_list[index], dtype=np.float32).reshape(-1, 4)
            # self.sample_file_list[index]の「-1」を「-2」に変更
            # print(f"points_2: {Path(str(self.sample_file_list[index]).replace('-1', '-2'))}")
            points_2 = np.fromfile(Path(str(self.sample_file_list[index]).replace("-1", "-2")), dtype=np.float32).reshape(-1, 4)
            # print(f"Loaded points_1 shape: {points_1.shape}")
            # print(f"Loaded points_2 shape: {points_2.shape}")

            transform_matrix = np.array([
                [-7.76033938e-01,  6.30395445e-01,  1.62980686e-02,  3.70604252e+01],
                [-6.28552900e-01, -7.75314141e-01,  6.10074928e-02,  7.68650390e+00],
                [ 5.11275041e-02,  3.71212911e-02,  9.97927931e-01, -6.12326037e-01],
                [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]
            ])

            try:
                # points_2 を box3d_lidar の座標系に変換
                # print(f"points_2 shape: {points_2.shape}")
                points_2_batch_id = points_2[:, 3]
                if points_2.shape[1] > 4:
                    points_2_features = points_2[:, 4:].astype(np.float32) # Extract features
                else:
                    points_2_features = None
                points_2_coord = points_2[:, 0:3].astype(np.float32)  # Extract XYZ coordinates
                # points_2_hom = np.hstack((points_2[:, 1:4], np.ones((points_2.shape[0], 1))))  # Convert to homogeneous coordinates
                points_2_hom = np.hstack((points_2_coord, np.ones((points_2.shape[0], 1))))  # Convert to homogeneous coordinates
                # points_2_transformed = (transform_matrix @ points_2_hom.T).T[:, :3].astype(np.float32)  # Apply transformation
                points_2_transformed = np.dot(transform_matrix, points_2_hom.T).T[:, :3].astype(np.float32)
                # points_2_transformed = points_2_transformed[:, [2, 1, 0]]  # Convert back to original axis order
                # points_2_transformed = np.hstack((points_2_batch_id[:, None], points_2_transformed))
                points_2_transformed = np.hstack((points_2_transformed, points_2_batch_id[:, None]))  # Add batch IDs back
                if points_2_features is not None:
                    points_2_transformed = np.hstack((points_2_transformed, points_2_features))  # Concatenate features
                points_2 = points_2_transformed
            except Exception:
                # 変換に失敗しても無視して読み込みを続行
                print(f"Failed to transform points_2: {points_2.shape}")
                pass

            # 変換後、points_1 と points_2 を結合して points_1 に格納し、
            # points_2 にはダミーの1点を入れる
            try:
                p1 = points_1.astype(np.float32)
                p2 = points_2.astype(np.float32)
                # # 1次元配列が来た場合に備えて形状を整える
                # if p1.ndim == 1:
                #     p1 = p1.reshape(1, -1)
                # if p2.ndim == 1:
                #     p2 = p2.reshape(1, -1)
                # c1 = p1.shape[1]
                # c2 = p2.shape[1]
                # if c1 < c2:
                #     pad = np.zeros((p1.shape[0], c2 - c1), dtype=np.float32)
                #     p1 = np.hstack((p1, pad))
                # elif c2 < c1:
                #     pad = np.zeros((p2.shape[0], c1 - c2), dtype=np.float32)
                #     p2 = np.hstack((p2, pad))
                merged = np.vstack((p1, p2))
                points_1 = merged
                # ダミー点を作成（0 埋め）
                dummy = np.zeros((1, merged.shape[1]), dtype=np.float32)
                points_2 = dummy
            except Exception:
                # フォールバックは既存の points_1/points_2 をそのまま使う
                pass
        elif self.ext == '.npy':
            points = np.load(self.sample_file_list[index])
        else:
            raise NotImplementedError

        input_dict = {
            # 'points': points,
            'points_1': points_1,
            'points_2': points_2,
            'frame_id': index,
            # 'raw_points_1': points_1,
            # 'raw_points_2': points_2,
        }

        data_dict = self.prepare_data(data_dict=input_dict)
        # print(f'points_1 shape: {data_dict["points_1"].shape}')
        # print(f'points_2 shape: {data_dict["points_2"].shape}')
        return data_dict


def parse_config():
    parser = argparse.ArgumentParser(description='arg parser')
    parser.add_argument('--cfg_file', type=str, default='cfgs/kitti_models/second.yaml',
                        help='specify the config for demo')
    parser.add_argument('--data_path', type=str, default='demo_data',
                        help='specify the point cloud data file or directory')
    # parser.add_argument('--data_path_2', type=str, default='demo_data',
    #                     help='specify the point cloud data file or directory')
    parser.add_argument('--ckpt', type=str, default=None, help='specify the pretrained model')
    parser.add_argument('--ext', type=str, default='.bin', help='specify the extension of your point cloud data file')

    args = parser.parse_args()

    cfg_from_yaml_file(args.cfg_file, cfg)

    return args, cfg


def main():
    args, cfg = parse_config()
    logger = common_utils.create_logger()
    logger.info('-----------------Quick Demo of OpenPCDet-------------------------')
    demo_dataset = DemoDataset(
        dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, training=False,
        root_path=Path(args.data_path), ext=args.ext, logger=logger
    )
    # demo_dataset_2 = DemoDataset(
    #     dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, training=False,
    #     root_path=Path(args.data_path_2), ext=args.ext, logger=logger
    # )
    # print(f"dataset 1: {demo_dataset_1}")
    # print(f"dataset 2: {demo_dataset_2}")
    # assert len(demo_dataset_1) == len(demo_dataset_2)
    logger.info(f'Total number of samples: \t{len(demo_dataset)}')

    # demo_dataset = demo_dataset_1 + demo_dataset_2

    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=demo_dataset)
    model.load_params_from_file(filename=args.ckpt, logger=logger, to_cpu=True)
    model.cuda()
    model.eval()

    # 集計用メトリクス初期化
    total_true_positives = 0
    total_false_positives = 0
    total_false_negatives = 0
    total_true_negatives = 0

    # 出力先ディレクトリを作成
    output_dir = Path('/home/nogu/OpenPCDet/output/data_size')
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg_basename = Path(args.cfg_file).stem
    # data_size_csv = output_dir / f"{cfg_basename}.csv"
    # key ごとに別ファイルを作る（suffix は _points1 / _points2）
    data_size_csv_p1 = output_dir / f"{cfg_basename}_points1.csv"
    data_size_csv_p2 = output_dir / f"{cfg_basename}_points2.csv"

    header = ["scene_index", "data_size", "chunks", "features_bytes", "indices_bytes", "other_bytes"]
    if not data_size_csv_p1.exists():
        try:
            with open(data_size_csv_p1, mode='w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(header)
        except Exception:
            pass
    if not data_size_csv_p2.exists():
        try:
            with open(data_size_csv_p2, mode='w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(header)
        except Exception:
            pass

    with torch.no_grad():
        for idx, data_dict in enumerate(demo_dataset):
            logger.info(f'Visualized sample index: \t{idx + 1}')
            data_dict = demo_dataset.collate_batch([data_dict])
            load_data_to_gpu(data_dict)
            pred_dicts, _ = model.forward(data_dict)

            # データサイズ情報をモデルから取得して CSV へ追記（if EDGE_MEASURE_DATA_SIZE）
            try:
                # detector インスタンスは model であり、そのクラスに _last_data_size_info が保存される
                detector = model
                if hasattr(detector, '_last_data_size_info') and detector._last_data_size_info is not None:
                    per_edge_info = detector._last_data_size_info
                    try:
                        # key ごとに別ファイルへ追記
                        for key, info in per_edge_info.items():
                            row = [idx, info.get('data_size', 0), info.get('chunks', 0), info.get('features_bytes', 0), info.get('indices_bytes', 0), info.get('other_bytes', 0)]
                            if 'points_1' in key or key.endswith('points_1'):
                                with open(data_size_csv_p1, mode='a', newline='') as f:
                                    writer = csv.writer(f)
                                    writer.writerow(row)
                            elif 'points_2' in key or key.endswith('points_2'):
                                with open(data_size_csv_p2, mode='a', newline='') as f:
                                    writer = csv.writer(f)
                                    writer.writerow(row)
                            else:
                                # 不明な key は points1 側に書く（保険）
                                with open(data_size_csv_p1, mode='a', newline='') as f:
                                    writer = csv.writer(f)
                                    writer.writerow(row)
                    except Exception:
                        pass
            except Exception:
                pass

            print("Inf in pred_boxes: ", np.any(np.isinf(pred_dicts[0]['pred_boxes'].cpu().numpy())))
            #print("Inf in pred_scores: ", np.any(np.isinf(pred_dicts[0]['pred_scores'].cpu().numpy())))
            #print("Inf in pred_labels: ", np.any(np.isinf(pred_dicts[0]['pred_labels'].cpu().numpy())))

            #pred_boxes = pred_dicts[0]['pred_boxes'].cpu().numpy()
            #pred_boxes[np.isinf(pred_boxes)] = np.nan
            #pred_dicts[0]['pred_boxes'] = torch.from_numpy(pred_boxes).to(data_dict['points'].device)
            pred_boxes = pred_dicts[0]['pred_boxes'].cpu().numpy()
            pred_scores = pred_dicts[0]['pred_scores'].cpu().numpy()
            pred_labels = pred_dicts[0]['pred_labels'].cpu().numpy()

            # 安全処理: NaN/Inf があれば排除してから処理
            valid_mask = np.isfinite(pred_scores) & np.all(np.isfinite(pred_boxes), axis=1)
            pred_boxes = pred_boxes[valid_mask]
            pred_scores = pred_scores[valid_mask]
            pred_labels = pred_labels[valid_mask]

            # スコア閾値で選択
            score_thresh = 0.1
            select_mask = pred_scores > score_thresh
            selected_boxes = pred_boxes[select_mask]
            selected_scores = pred_scores[select_mask]
            selected_labels = pred_labels[select_mask].astype(int)

            # クラス名マッピングの確認（0-based / 1-based の両方を表示）
            cls_names = cfg.CLASS_NAMES
            unique_raw = np.unique(pred_labels).astype(int) if pred_labels.size > 0 else np.array([], dtype=int)
            print("DEBUG: unique raw pred_labels:", unique_raw)
            mapped_0_based = [cls_names[l] if 0 <= l < len(cls_names) else 'UNK' for l in unique_raw]
            mapped_1_based = [cls_names[l-1] if 1 <= l <= len(cls_names) else 'UNK' for l in unique_raw]
            print("DEBUG: mapped (0-based):", mapped_0_based)
            print("DEBUG: mapped (1-based):", mapped_1_based)

            # 上位いくつかの予測を表示（デバッグ用、表示は控えめ）
            for i in range(min(5, selected_boxes.shape[0])):
                print(f"DEBUG pred[{i}] score={selected_scores[i]:.4f} raw_label={selected_labels[i]}",
                      f"mapped_0={cls_names[selected_labels[i]] if 0 <= selected_labels[i] < len(cls_names) else 'UNK'}",
                      f"box={selected_boxes[i]}")

            # クラスごとの検出数（デバッグ）
            from collections import Counter
            class_counts = Counter(selected_labels.tolist())
            print("DEBUG selected class counts:", dict(class_counts))

            # 注意: 以下の簡易集計はデバッグ目的です。正確な評価は保存->評価スクリプトで行ってください。
            # ここでは "Car" を cls_names の中の何番目として扱うかを確認してから集計します。
            try:
                # まず "Car" がクラス名リストのどのインデックスかを探索（0-based）
                if 'Car' in cls_names:
                    car_idx_0 = cls_names.index('Car')
                    # モデルの pred_labels が 0-based の場合を想定してチェック
                    num_cars_detected = int(class_counts.get(car_idx_0, 0))
                else:
                    # Car がクラスリストにない場合は 0 とする
                    num_cars_detected = 0
            except Exception:
                num_cars_detected = 0

            # 簡易 TP/FP/FN の算出（1つ以上の Car を検出したら TP=1 とする簡易ロジック）
            if num_cars_detected > 0:
                true_positives = 1
                false_positives = max(0, num_cars_detected - 1)
                false_negatives = 0
            else:
                true_positives = 0
                false_positives = 0
                false_negatives = 1

            total_true_positives += true_positives
            total_false_positives += false_positives
            total_false_negatives += false_negatives


            # for i in range(len(selected_boxes)):
            #     print(f"Box {i+1}: {selected_boxes[i]}")
            #     print(f"Score: {selected_scores[i]}")
            #     print(f"Label: {selected_labels[i]}")
            #     print("---------------")

            transform_matrix = np.array([
                [-7.76033938e-01,  6.30395445e-01,  1.62980686e-02,  3.70604252e+01],
                [-6.28552900e-01, -7.75314141e-01,  6.10074928e-02,  7.68650390e+00],
                [ 5.11275041e-02,  3.71212911e-02,  9.97927931e-01, -6.12326037e-01],
                [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]
            ])

            # points_2 を box3d_lidar の座標系に変換
            points_2 = data_dict['points_2'].cpu().numpy()
            # points_2 = data_dict['raw_points_2'].cpu().numpy().squeeze(0)
            # print(f"points_2 shape: {points_2.shape}")
            points_2_batch_id = points_2[:, 0]
            if points_2.shape[1] > 4:
                points_2_features = points_2[:, 4:].astype(np.float32) # Extract features
            else:
                points_2_features = None
            points_2_hom = np.hstack((points_2[:, 1:4], np.ones((points_2.shape[0], 1))))  # Convert to homogeneous coordinates
            # points_2_transformed = (transform_matrix @ points_2_hom.T).T[:, :3].astype(np.float32)  # Apply transformation
            points_2_transformed = np.dot(transform_matrix, points_2_hom.T).T[:, :3].astype(np.float32)
            points_2_transformed = np.hstack((points_2_batch_id[:, None], points_2_transformed))
            if points_2_features is not None:
                points_2_transformed = np.hstack((points_2_transformed, points_2_features))  # Concatenate features

            # points_1 と points_2_transformed を結合
            # points = np.vstack((data_dict['points_1'].cpu().numpy(), points_2_transformed))
            # points = np.vstack((data_dict['points_1'].cpu().numpy(), points_2))
            # points = np.vstack((data_dict['raw_points_1'].cpu().numpy().squeeze(0), points_2_transformed)).astype(np.float32)

            # Visualize
            # V.draw_scenes(
            #     points=points[:, 1:], ref_boxes=selected_boxes,
            #     ref_scores=selected_scores, ref_labels=selected_labels
            #     )

            V.draw_scenes(
                points_1=data_dict['points_1'][:, 1:], points_2=points_2_transformed[:, 1:], ref_boxes=selected_boxes,
                ref_scores=selected_scores, ref_labels=selected_labels
                )

            # V.draw_scenes(
            #     points=data_dict['points_1'][:, 1:], ref_boxes=selected_boxes,
            #     ref_scores=selected_scores, ref_labels=selected_labels
            #     )

            # if not OPEN3D_FLAG:
            #     mlab.show(stop=True)

            # os.sync()

    # Calculate metrics
    # accuracy = (total_true_positives + total_true_negatives) / (total_true_positives + total_false_positives + total_false_negatives + total_true_negatives)
    # precision = total_true_positives / (total_true_positives + total_false_positives)
    # recall = total_true_positives / (total_true_positives + total_false_negatives)
    # f_measure = 2 * (precision * recall) / (precision + recall)



    # 終了（時間計測結果は出力しない）
    print("---------------**************-------------------")
    # print(f"Accuracy: {accuracy}")
    # print(f"Precision: {precision}")
    # print(f"Recall: {recall}")
    # print(f"F-measure: {f_measure}")
    #print((end_time-start_time)/109)
    print("---------------**************-------------------")
    logger.info('Demo done.')


if __name__ == '__main__':
    main()
