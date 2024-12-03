import argparse
import glob
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import precision_recall_curve, average_precision_score
from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import DatasetTemplate
from pcdet.models import build_network, load_data_to_gpu
from pcdet.utils import common_utils

def calculate_iou(box1, box2):
    """2つの3DボックスのIoUを計算する"""
    # box1 と box2 の形式: [x_center, y_center, z_center, length, width, height]
    # 交差領域のボックスを計算
    intersection_min = np.maximum(box1[:3] - box1[3:]/2, box2[:3] - box2[3:]/2)
    intersection_max = np.minimum(box1[:3] + box1[3:]/2, box2[:3] + box2[3:]/2)
    intersection_size = np.maximum(intersection_max - intersection_min, 0)
    intersection_volume = intersection_size[0] * intersection_size[1] * intersection_size[2]

    # 各ボックスの体積を計算
    box1_volume = box1[3] * box1[4] * box1[5]
    box2_volume = box2[3] * box2[4] * box2[5]

    # IoUを計算
    union_volume = box1_volume + box2_volume - intersection_volume
    iou = intersection_volume / union_volume
    return iou

def filter_points_by_range(points, point_cloud_range):
    """
    ポイントクラウドデータを指定された範囲内にフィルタリングする関数
    points: (N, 4) のポイントデータ
    point_cloud_range: [xmin, ymin, zmin, xmax, ymax, zmax] の範囲
    """
    x_min, y_min, z_min, x_max, y_max, z_max = point_cloud_range
    mask = (points[:, 0] >= x_min) & (points[:, 0] <= x_max) & \
           (points[:, 1] >= y_min) & (points[:, 1] <= y_max) & \
           (points[:, 2] >= z_min) & (points[:, 2] <= z_max)
    return points[mask]


class DemoDataset(DatasetTemplate):
    def __init__(self, dataset_cfg, class_names, training=True, root_path=None, logger=None, ext='.bin', label_path=None):
        super().__init__(dataset_cfg=dataset_cfg, class_names=class_names, training=training, root_path=root_path, logger=logger)
        self.root_path = root_path
        self.ext = ext
        self.label_path = label_path
        data_file_list = glob.glob(str(root_path / f'*{self.ext}')) if self.root_path.is_dir() else [self.root_path]
        data_file_list.sort()
        self.sample_file_list = data_file_list
        
        if label_path is not None:
            self.label_file_list = glob.glob(str(Path(label_path) / '*.txt'))
            self.label_file_list.sort()
        else:
            self.label_file_list = None

    def __len__(self):
        return len(self.sample_file_list)

    def __getitem__(self, index):
        if self.ext == '.bin':
            points = np.fromfile(self.sample_file_list[index], dtype=np.float32).reshape(-1, 4)
        elif self.ext == '.npy':
            points = np.load(self.sample_file_list[index])
        else:
            raise NotImplementedError

        # print(f"Points shape: {points.shape}")
        # print(f"Points data (sample): {points[:5]}")

        # 範囲内のデータのみをフィルタリング
        point_cloud_range = [-5, -70, -10, 75, 50, 0]  # モデルの設定に合わせて修正
        points = filter_points_by_range(points, point_cloud_range)

        # print(f"Filtered points shape: {points.shape}")  # データの範囲を確認

        input_dict = {
            'points': points,
            'frame_id': index,
        }

        if self.label_file_list is not None:
            label_file = self.label_file_list[index]
            with open(label_file, 'r') as f:
                labels = []
                for line in f:
                    parts = line.strip().split()
                    object_type = parts[0]
                    l, w, h = float(parts[8]), float(parts[9]), float(parts[10])
                    x_center, y_center, z_center = float(parts[11]), float(parts[12]), float(parts[13])
                    box = [x_center, y_center, z_center, l, w, h]
                    labels.append({
                        'class': object_type,
                        'box': np.array(box)
                    })
            input_dict['labels'] = labels

        data_dict = self.prepare_data(data_dict=input_dict)
        return data_dict

def parse_config():
    parser = argparse.ArgumentParser(description='arg parser')
    parser.add_argument('--cfg_file', type=str, default='cfgs/kitti_models/second.yaml', help='specify the config for demo')
    parser.add_argument('--data_path', type=str, default='demo_data', help='specify the point cloud data file or directory')
    parser.add_argument('--ckpt', type=str, default=None, help='specify the pretrained model')
    parser.add_argument('--ext', type=str, default='.bin', help='specify the extension of your point cloud data file')
    parser.add_argument('--label_path', type=str, default=None, help='specify the path to label files')

    args = parser.parse_args()
    cfg_from_yaml_file(args.cfg_file, cfg)
    return args, cfg

def main():
    args, cfg = parse_config()
    logger = common_utils.create_logger()
    logger.info('-----------------Quick Demo of OpenPCDet-------------------------')
    
    demo_dataset = DemoDataset(
        dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, training=False,
        root_path=Path(args.data_path), ext=args.ext, logger=logger, label_path=args.label_path
    )
    logger.info(f'Total number of samples: \t{len(demo_dataset)}')

    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=demo_dataset)
    print(f"Loading model from {args.ckpt}")
    model.load_params_from_file(filename=args.ckpt, logger=logger, to_cpu=True)
    model.cuda()
    print("Model loaded and moved to GPU")
    model.eval()

    all_true_labels = []
    all_pred_scores = []

    with torch.no_grad():
        for idx, data_dict in enumerate(demo_dataset):
            logger.info(f'Visualized sample index: \t{idx + 1}')
            data_dict = demo_dataset.collate_batch([data_dict])

            # ラベル情報（非数値データ）を一時的に保持し、data_dict からは除外
            labels = None
            if 'labels' in data_dict:
                labels = data_dict.pop('labels')

            # print(data_dict)

            load_data_to_gpu(data_dict)
            pred_dicts, _ = model.forward(data_dict)

            pred_boxes = pred_dicts[0]['pred_boxes'].cpu().numpy()
            pred_scores = pred_dicts[0]['pred_scores'].cpu().numpy()

            # print(f"Predicted boxes: {pred_boxes}")
            # print(f"Predicted scores: {pred_scores}")

            # ラベルが存在する場合に処理を進める
            if labels is not None:
                gt_boxes = [label['box'] for label in labels[0]]  # ここでラベルを再利用
            # gt_boxes = [label['box'] for label in data_dict['labels']]

                if len(pred_boxes) == 0:
                    # 予測がない場合、全てのグラウンドトゥルースに対して0を追加
                    for _ in gt_boxes:
                        all_pred_scores.append(0)  # デフォルトのスコア（0など）
                        all_true_labels.append(0)  # 誤検出がないため負例として扱う
                else:
                    for pred_box, pred_score in zip(pred_boxes, pred_scores):
                        for gt_box in gt_boxes:
                            iou = calculate_iou(pred_box[:6], gt_box)  
                            all_pred_scores.append(pred_score)
                            all_true_labels.append(1 if iou >= 0.5 else 0)

    print("all_true_labels:", all_true_labels)
    print("all_pred_scores:", all_pred_scores)

    precision, recall, _ = precision_recall_curve(all_true_labels, all_pred_scores)
    ap_score = average_precision_score(all_true_labels, all_pred_scores)

    print("---------------**************-------------------")
    print(f"AP: {ap_score}")
    print(f"Precision: {precision}")
    print(f"Recall: {recall}")
    print("---------------**************-------------------")
    logger.info('Demo done.')

if __name__ == '__main__':
    main()
