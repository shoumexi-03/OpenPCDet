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
            # print(f"points_1 shape: {points_1.shape}")
            # print(f"points_2 shape: {points_2.shape}")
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

    start_time = time.time()
    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=demo_dataset)
    model.load_params_from_file(filename=args.ckpt, logger=logger, to_cpu=True)
    model.cuda()
    model.eval()

    # Initialize metrics
    total_true_positives = 0
    total_false_positives = 0
    total_false_negatives = 0
    total_true_negatives = 0

    with torch.no_grad():
        for idx, data_dict in enumerate(demo_dataset):
            logger.info(f'Visualized sample index: \t{idx + 1}')
            data_dict = demo_dataset.collate_batch([data_dict])
            load_data_to_gpu(data_dict)
            pred_dicts, _ = model.forward(data_dict)

            print("Inf in pred_boxes: ", np.any(np.isinf(pred_dicts[0]['pred_boxes'].cpu().numpy())))
            #print("Inf in pred_scores: ", np.any(np.isinf(pred_dicts[0]['pred_scores'].cpu().numpy())))
            #print("Inf in pred_labels: ", np.any(np.isinf(pred_dicts[0]['pred_labels'].cpu().numpy())))

            #pred_boxes = pred_dicts[0]['pred_boxes'].cpu().numpy()
            #pred_boxes[np.isinf(pred_boxes)] = np.nan
            #pred_dicts[0]['pred_boxes'] = torch.from_numpy(pred_boxes).to(data_dict['points'].device)
            pred_boxes = pred_dicts[0]['pred_boxes'].cpu().numpy()
            pred_scores = pred_dicts[0]['pred_scores'].cpu().numpy()
            pred_labels = pred_dicts[0]['pred_labels'].cpu().numpy()

            selected_boxes = pred_boxes[pred_scores > 0.1]
            selected_scores = pred_scores[pred_scores > 0.1]
            selected_labels = pred_labels[pred_scores > 0.1]


            # 手动设置每个样本的正确答案
            gt_labels = np.array([1])  # "Car" 类别标签，假设为 1

            # # 检查预测结果中是否有检测到 "Car"
            num_cars_detected = np.sum(selected_labels == 1)

            if num_cars_detected > 0:
                # 只计算第一个检测到的 "Car" 为 True Positive
                true_positives = 1
                false_positives = num_cars_detected - 1  # 其余的均算作 False Positives
                false_negatives = 0  # 因为至少检测到了一个车
            else:
                # 没有检测到 "Car"
                true_positives = 0
                false_positives = 0
                false_negatives = 1  # 视为漏检

            # 计算多余的误报 (False Positives)
            false_positives = max(0, np.sum(selected_labels == 1) - 1)  # 多于一个Car则视为误报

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

            # V.draw_scenes(
            #     points_1=data_dict['points_1'][:, 1:], points_2=points_2_transformed[:, 1:], ref_boxes=selected_boxes,
            #     ref_scores=selected_scores, ref_labels=selected_labels
            #     )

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



    end_time = time.time()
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
