import argparse
import glob
from pathlib import Path
import numpy as np
import pandas as pd
import time
import open3d as o3d
import matplotlib.pyplot as plt
import cv2
from visual_utils import open3d_vis_utils as V
from sklearn.metrics import precision_recall_curve, average_precision_score

from pcdet.ops.iou3d_nms import iou3d_nms_utils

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

from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import DatasetTemplate
from pcdet.models import build_network, load_data_to_gpu
from pcdet.utils import common_utils

MAP_CLASS_TO_KITTI = {
    "Car": "Car", "LongVehicle": "Car",
    "ScooterRider": "Pedestrian", "Pedestrian": "Pedestrian",
    "BicycleRider": "Pedestrian", "MotorcyleRider": "Pedestrian",
    "Scooter": "Pedestrian",
    "TrashCan": "Truck", "Van": "Truck", "Bus": "Truck",
    "Truck": "Truck", "ConstructionCart": "Truck"
}

class_to_name = {
    0: 'Car',
    1: 'Bus',
    2: 'TrashCan',
    3: 'Scooter',
    4: 'Pedestrian',
    5: 'Van',
    6: 'Truck',
    7: 'BicycleRider',
    8: 'ScooterRider',
    9: 'MotorcyleRider',
    10: 'LongVehicle',
    11: 'ConstructionCart'
}

KITTI_CLASS_IDS = {"Car": 0, "Pedestrian": 1, "Truck": 2}

range_limits = [-14, -31, -7, 58, 41, 2]

def create_lineset_from_obb(box, color=(1, 0, 0)):
    """
    (x, y, z, l, w, h, yaw) のフォーマットのボックス情報から LineSet を作成
    """
    center = np.array(box[:3])  # (x, y, z)
    extent = np.array([box[3], box[4], box[5]])  # (l, w, h)
    yaw = box[6]  # 回転角度

    # OrientedBoundingBox の作成
    obb = o3d.geometry.OrientedBoundingBox(center, o3d.geometry.get_rotation_matrix_from_xyz((0, 0, yaw)), extent)
    
    # ボックスの頂点座標を取得
    vertices = np.asarray(obb.get_box_points())

    # ボックスのエッジを定義（8つの頂点を結ぶ線）
    lines = [
        [0, 1], [1, 6], [6, 3], [3, 0],  # 底面
        [2, 7], [7, 4], [4, 5], [5, 2],  # 上面
        [0, 2], [1, 7], [6, 4], [3, 5]   # 側面
    ]

    # LineSet の作成
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(vertices)  # 頂点
    line_set.lines = o3d.utility.Vector2iVector(lines)  # エッジ
    line_set.colors = o3d.utility.Vector3dVector([color] * len(lines))  # 色を設定

    return line_set

def create_box_lines(center, extent, yaw, color, linewidth=10):
    """OrientedBoundingBox を LineSet に変換し、線を太くする"""
    obb = o3d.geometry.OrientedBoundingBox(center, o3d.geometry.get_rotation_matrix_from_xyz((0, 0, yaw)), extent)
    obb.color = color

    # ボックスの頂点を取得
    vertices = np.asarray(obb.get_box_points())

    # ボックスの辺を定義 (各辺の接続関係)
    edges = [
        [0, 1], [1, 2], [2, 3], [3, 0],  # 下部の四角形
        [4, 5], [5, 6], [6, 7], [7, 4],  # 上部の四角形
        [0, 4], [1, 5], [2, 6], [3, 7]   # 上下を繋ぐ辺
    ]

    # エッジを作成
    lines = np.array(edges)

    # エッジの太さを擬似的に変更するために、複製する
    vertices_thick = np.vstack([vertices] * linewidth)
    lines_thick = np.vstack([lines + i * len(vertices) for i in range(linewidth)])

    # `LineSet` を作成
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(vertices_thick)
    line_set.lines = o3d.utility.Vector2iVector(lines_thick)
    line_set.colors = o3d.utility.Vector3dVector([color] * len(lines_thick))

    return line_set

def visualize_boxes_open3d(pred_boxes, gt_boxes, points_1=None, points_2=None):
    vis = o3d.visualization.Visualizer()
    vis.create_window()

    render_option = vis.get_render_option()
    render_option.point_size = 3.0  # ここで点のサイズを変更
    # render_option.line_width = 10.0  # ここで線の太さを変更

    # 予測ボックス (赤)
    for box in pred_boxes:
        center = np.array(box[:3])  # (x, y, z)
        extent = np.array([box[3], box[4], box[5]])  # (l, w, h)
        yaw = box[6]  # 回転角度

        obb = o3d.geometry.OrientedBoundingBox(center, o3d.geometry.get_rotation_matrix_from_xyz((0, 0, yaw)), extent)
        obb.color = (1, 0, 0)  # 赤色
        vis.add_geometry(obb)
        # line_set = create_box_lines(center, extent, yaw, (1, 0, 0))
        # vis.add_geometry(line_set)

    # グラウンドトゥルースボックス (緑)
    for box in gt_boxes:
        center = np.array(box[:3])  # (x, y, z)
        extent = np.array([box[3], box[4], box[5]])  # (l, w, h)
        yaw = box[6]  # 回転角度

        obb = o3d.geometry.OrientedBoundingBox(center, o3d.geometry.get_rotation_matrix_from_xyz((0, 0, yaw)), extent)
        obb.color = (0, 1, 0)  # 緑色
        vis.add_geometry(obb)
        # line_set = create_box_lines(center, extent, yaw, (0, 1, 0))
        # vis.add_geometry(line_set)

    # 点群 (青)
    # if points is not None:
    #     # print(f"Points: {points.shape}")
    #     # print(f"Points[0]: {points[0]}")
    #     # LiDAR 点群の可視化
    #     pcd = o3d.geometry.PointCloud()
    #     pcd.points = o3d.utility.Vector3dVector(points[:, 1:4])  # x, y, z 座標のみ使用
    #     pcd.colors = o3d.utility.Vector3dVector(np.tile([0, 0, 1], (points.shape[0], 1)))  # 青色
    #     vis.add_geometry(pcd)

    # 点群 (青)
    if points_1 is not None:
        # LiDAR 点群の可視化
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points_1[:, 1:4])  # x, y, z 座標のみ使用
        pcd.colors = o3d.utility.Vector3dVector(np.tile([0, 0, 1], (points_1.shape[0], 1)))  # 青色
        vis.add_geometry(pcd)

    # 点群 (オレンジ)
    if points_2 is not None:
        # 座標変換
        transform_matrix = np.array([
            [-7.76033938e-01,  6.30395445e-01,  1.62980686e-02,  3.70604252e+01],
            [-6.28552900e-01, -7.75314141e-01,  6.10074928e-02,  7.68650390e+00],
            [ 5.11275041e-02,  3.71212911e-02,  9.97927931e-01, -6.12326037e-01],
            [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]
        ])

        points_2_hom = np.hstack((points_2[:, 1:4], np.ones((points_2.shape[0], 1))))
        points_2_transformed = np.dot(transform_matrix, points_2_hom.T).T[:, :3].astype(np.float32)

        # LiDAR 点群の可視化
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points_2_transformed)
        pcd.colors = o3d.utility.Vector3dVector(np.tile([1, 0.5, 0], (points_2.shape[0], 1))) # オレンジ色
        vis.add_geometry(pcd)

    vis.run()
    vis.destroy_window()


def compute_iou(boxes1, boxes2):
    """ Compute IoU between two sets of boxes """
    iou_matrix = iou3d_nms_utils.boxes_iou3d_gpu(boxes1, boxes2)  # Uses existing function
    return iou_matrix

import numpy as np
import torch

def compute_tp_fp(pred_boxes, pred_scores, gt_boxes, iou_thresh=0.5, score_thresh=0.1):
    """ Compute True Positives (TP) and False Positives (FP) """

    # 予測と GT の初期数を確認 (デバッグ用)
    # print(f"Initial Pred Boxes: {pred_boxes.shape}")  
    # print(f"Initial GT Boxes: {gt_boxes.shape}")  

    # 1️⃣ GT または予測が空ならゼロを返す
    if pred_boxes.numel() == 0 or gt_boxes.numel() == 0:
        print("No predictions or GT boxes found.")  # デバッグ用
        return np.zeros(0), np.zeros(0), np.zeros(0)  

    # 2️⃣ スコアしきい値でフィルタリング
    score_mask = pred_scores > score_thresh
    if score_mask.sum() == 0:
        print("No predictions above score threshold.")  # デバッグ用
        return np.zeros(0), np.zeros(0), np.zeros(0)  

    pred_boxes = pred_boxes[score_mask]
    pred_scores = pred_scores[score_mask]

    # 3️⃣ フィルタ後に予測が空かどうかチェック
    if pred_boxes.numel() == 0:
        print("Empty tensor after score filtering.")  # デバッグ用
        return np.zeros(0), np.zeros(0), np.zeros(0)  

    # 4️⃣ **GT / 予測を GPU に移動**
    device = pred_boxes.device  # 予測と同じデバイスに揃える
    if not gt_boxes.is_cuda:
        gt_boxes = gt_boxes.to(device)

    # print(f'Pred Boxes num: {pred_boxes.shape[0]}, GT Boxes num: {gt_boxes.shape[0]}')  # デバッグ用

    # 5️⃣ IoU 行列の計算
    iou_matrix = compute_iou(pred_boxes, gt_boxes)  # IoU を計算

    # print(f"Computed IoU Matrix: {iou_matrix.shape}")  # デバッグ用

    # 6️⃣ 最大 IoU を取得
    max_ious, max_indices = iou_matrix.max(dim=1)

    # print(f"Max IoUs: {max_ious}")  # デバッグ用

    # 7️⃣ IoU しきい値で TP / FP を決定
    tp = (max_ious >= iou_thresh).cpu().numpy().astype(int)
    fp = (tp == 0).astype(int)  # `np.logical_not(tp)` の代わりに明示的に 0/1 を変換

    return tp, fp, pred_scores.cpu().numpy()


# def compute_tp_fp(pred_boxes, pred_scores, gt_boxes, iou_thresh=0.5, score_thresh=0.1):
#     """ Compute True Positives (TP) and False Positives (FP) """

#     # print(f"Initial Pred Boxes: {pred_boxes.shape}")  # 追加
#     # print(f"Initial GT Boxes: {gt_boxes.shape}")  # 追加

#     if len(pred_boxes) == 0 or len(gt_boxes) == 0:
#         print("No predictions or GT boxes found.")  # 追加
#         return np.zeros(0), np.zeros(0), np.zeros(0)  # 予測がない場合

#     score_mask = pred_scores > score_thresh
#     if score_mask.sum() == 0:
#         print("No predictions above score threshold.")  # 追加
#         return [], [], []  # スコアが閾値未満の場合

#     pred_boxes = pred_boxes[score_mask]
#     pred_scores = pred_scores[score_mask]

#     if pred_boxes.numel() == 0:
#         print("Empty tensor after score filtering.")  # 追加
#         return np.zeros(0), np.zeros(0), np.zeros(0)  # 空のテンソル処理

#     # **GT を GPU に移動**
#     if not gt_boxes.is_cuda:
#         gt_boxes = gt_boxes.cuda()

#     # print(f'Pred Boxes num: {pred_boxes.shape[0]}, GT Boxes num: {gt_boxes.shape[0]}')  # 追加

#     iou_matrix = compute_iou(pred_boxes, gt_boxes)

#     # print(f"Computed IoU Matrix: {iou_matrix.shape}")  # 追加

#     max_ious, max_indices = iou_matrix.max(dim=1)

#     # print(f"Max IoUs: {max_ious}")  # 追加
#     # print(f"TPs: {(max_ious >= iou_thresh).cpu().numpy().astype(int)}")  # 追加
#     # print(f"FPs: {np.logical_not(max_ious.cpu().numpy() >= iou_thresh).astype(int)}")  # 修正

#     tp = (max_ious >= iou_thresh).cpu().numpy().astype(int)
#     fp = np.logical_not(tp).astype(int)

#     return tp, fp, pred_scores.cpu().numpy()

# def compute_tp_fp(pred_boxes, pred_scores, gt_boxes, iou_thresh=0.5, score_thresh=0.1):
#     if len(pred_boxes) == 0 or len(gt_boxes) == 0:
#         return np.zeros(0), np.zeros(0), np.zeros(0)
    
#     score_mask = pred_scores > score_thresh
#     if score_mask.sum() == 0:
#         return [], [], []
    
#     pred_boxes = pred_boxes[score_mask]
#     pred_scores = pred_scores[score_mask]
    
#     if not gt_boxes.is_cuda:
#         gt_boxes = gt_boxes.cuda()
    
#     iou_matrix = compute_iou(pred_boxes, gt_boxes)
#     max_ious, max_indices = iou_matrix.max(dim=1)
    
#     tp = (max_ious >= iou_thresh).cpu().numpy().astype(int)
#     fp = np.logical_not(tp).astype(int)
    
#     return tp, fp, pred_scores.cpu().numpy()

# def evaluate_ap(pred_dicts, recall_dicts, iou_thresholds=[0.3, 0.5, 0.7], score_thresh=0.1):
#     class_ap = {}
    
#     tp_list = []
#     fp_list = []
#     score_list = []
#     num_gt = {cls_id: 0 for cls_id in KITTI_CLASS_IDS.values()}
    
#     for scene_idx, (pred_dict, recall_dict) in enumerate(zip(pred_dicts, recall_dicts)):
#         print(f"Processing Scene {scene_idx + 1}...")  # 追加
#         pred_boxes = pred_dict['pred_boxes']
#         pred_scores = pred_dict['pred_scores']
#         pred_labels = torch.tensor([
#             KITTI_CLASS_IDS[MAP_CLASS_TO_KITTI[class_to_name[int(label.item())-1]]]
#             for label in pred_dict['pred_labels']
#         ])
        
#         gt_boxes = recall_dict['gt_boxes']
#         gt_labels = torch.tensor([
#             KITTI_CLASS_IDS[MAP_CLASS_TO_KITTI[label]]
#             for label in recall_dict['gt_classes']
#         ])
        
#         for cls_id in KITTI_CLASS_IDS.values():
#             pred_mask = (pred_labels == cls_id)
#             gt_mask = (gt_labels == cls_id)
            
#             tp, fp, scores = compute_tp_fp(pred_boxes[pred_mask], pred_scores[pred_mask], gt_boxes[gt_mask])
            
#             tp_list.extend(tp)
#             fp_list.extend(fp)
#             score_list.extend(scores)
#             num_gt[cls_id] += gt_mask.sum().item()
    
#     for cls_id in KITTI_CLASS_IDS.values():
#         class_ap[cls_id] = {}
        
#         for iou_thresh in iou_thresholds:
#             precision, recall = compute_precision_recall(np.array(tp_list), np.array(fp_list), np.array(score_list), num_gt[cls_id])
#             class_ap[cls_id][f'AP_{iou_thresh}'] = compute_ap(precision, recall)
    
#     map_results = {f'mAP_{iou}': sum(class_ap[cls].get(f'AP_{iou}', 0) for cls in class_ap) / len(class_ap) for iou in iou_thresholds}
    
#     return class_ap, map_results

def compute_precision_recall(tp, fp, scores, num_gt):
    """ Compute Precision and Recall """
    sorted_indices = np.argsort(-scores)  # スコアの降順でソート
    tp, fp = tp[sorted_indices], fp[sorted_indices]

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)

    precision = cum_tp / np.maximum(cum_tp + cum_fp, 1e-6)
    recall = cum_tp / np.maximum(num_gt, 1e-6)

    for i in range(1, len(precision)-1):
        assert recall[i] <= recall[i+1]

    # (0.0, max(precision)) を追加
    if len(precision) > 0:
        max_precision = np.max(precision)
        precision = np.insert(precision, 0, max_precision)  # 先頭に max(precision) を追加
        recall = np.insert(recall, 0, 0.0)  # 先頭に 0.0 を追加

    return precision, recall

def compute_ap(precision, recall):
    """ Compute Average Precision using AP metric """
    return np.trapz(precision, recall)  # Numerical integration

def evaluate_ap(pred_dicts, recall_dicts, iou_thresholds=[0.3, 0.5, 0.7], score_thresh=0.1):
    """ Compute AP for each class at different IoU thresholds """
    class_ap = {}

    all_pred_boxes = [d['pred_boxes'] for d in pred_dicts]
    all_pred_scores = [d['pred_scores'] for d in pred_dicts]
    all_pred_labels = [
        torch.tensor([
            KITTI_CLASS_IDS[MAP_CLASS_TO_KITTI[class_to_name[int(label.item())-1]]]
            for label in d['pred_labels']
        ])
        for d in pred_dicts
    ]

    # print(f"Pred Boxes: {all_pred_boxes}")
    # print(f"Pred Scores: {all_pred_scores}")
    # print(f"Pred Labels: {all_pred_labels}")

    all_gt_boxes = [d['gt_boxes'] for d in recall_dicts if 'gt_boxes' in d and d['gt_boxes'] is not None]
    all_gt_labels = [
        torch.tensor([
            KITTI_CLASS_IDS[MAP_CLASS_TO_KITTI[label]]
            for label in d['gt_classes']
        ])
        for d in recall_dicts
    ]

    # print(f"GT Boxes: {all_gt_boxes}")
    # print(f"GT Labels: {all_gt_labels}")

    if range_limits is not None:
        for i in range(len(all_gt_boxes)):
            all_gt_boxes[i], all_gt_labels[i] = filter_gt_boxes_within_range(all_gt_boxes[i], all_gt_labels[i], range_limits)

    # # 各バッチのデータを可視化
    # for i in range(len(all_pred_boxes)):
    #     visualize_boxes_open3d(all_pred_boxes[i].cpu().numpy(), all_gt_boxes[i].cpu().numpy())

    # クラスごとの総数を計算
    num_gt = [
        sum((all_gt_labels[i] == cls_id).sum().item() for i in range(len(all_gt_labels)))
        for cls_id in [0, 1, 2]
    ]
    print(f"Num GT: {num_gt}")

    gt_boxes_by_class = [
        {
            cls_id: all_gt_boxes[i][all_gt_labels[i] == cls_id]
            if (all_gt_labels[i] == cls_id).sum().item() > 0 else torch.empty((0, all_gt_boxes[i].shape[1]))
            for cls_id in [0, 1, 2]
        }
        for i in range(len(all_gt_labels))
    ]
    # print(f"GT Boxes by Class: {gt_boxes_by_class}")

    # IoUを計算
    for cls_id in [0, 1, 2]:
        print(f"Computing AP for Class: {cls_id}")
        class_ap[cls_id] = {}

        for iou_thresh in iou_thresholds:
            print(f"Computing AP for IoU Threshold: {iou_thresh}")
            tp_list = []
            fp_list = []
            score_list = []

            for i in range(len(all_pred_labels)):
                pred_mask = (all_pred_labels[i] == cls_id)
                gt_mask = (all_gt_labels[i] == cls_id)

                tp, fp, scores = compute_tp_fp(all_pred_boxes[i][pred_mask], all_pred_scores[i][pred_mask], gt_boxes_by_class[i][cls_id], iou_thresh, score_thresh)

                tp_list.extend(tp)
                fp_list.extend(fp)
                score_list.extend(scores)

            # print(f"TPs: {tp_list}")
            # print(f"FPs: {fp_list}")
            # print(f"Scores: {score_list}")

            precision, recall = compute_precision_recall(np.array(tp_list), np.array(fp_list), np.array(score_list), num_gt[cls_id])
            class_ap[cls_id][f'AP_{iou_thresh}'] = compute_ap(precision, recall)

    map_results = {f'mAP_{iou}': 0 for iou in iou_thresholds}
    for iou in iou_thresholds:
        ap_values = [class_ap[cls][f'AP_{iou}'] for cls in class_ap if f'AP_{iou}' in class_ap[cls]]
        map_results[f'mAP_{iou}'] = sum(ap_values) / len(ap_values) if ap_values else 0.0

    return class_ap, map_results


# def evaluate_ap(pred_dicts, recall_dicts, iou_thresholds=[0.3, 0.5, 0.7], score_thresh=0.1):
#     """ Compute AP for each class at different IoU thresholds """
#     class_ap = {}
#     # num_gt = sum(d.get('gt', 0) for d in recall_dicts)
    
#     # all_pred_boxes = torch.cat([d['pred_boxes'] for d in pred_dicts])
#     # all_pred_scores = torch.cat([d['pred_scores'] for d in pred_dicts])
#     # all_pred_labels = torch.cat([
#     #     torch.tensor([KITTI_CLASS_IDS[MAP_CLASS_TO_KITTI[class_to_name[int(label.item())-1]]]]) 
#     #     for d in pred_dicts for label in d['pred_labels']
#     # ])
#     all_pred_boxes = [d['pred_boxes'] for d in pred_dicts]
#     all_pred_scores = [d['pred_scores'] for d in pred_dicts]
#     # all_pred_labels = [
#     #     [KITTI_CLASS_IDS[MAP_CLASS_TO_KITTI[class_to_name[int(label.item())-1]]]]
#     #     for d in pred_dicts for label in d['pred_labels']
#     # ]
#     all_pred_labels = [
#         torch.tensor([
#             KITTI_CLASS_IDS[MAP_CLASS_TO_KITTI[class_to_name[int(label.item())-1]]]
#             for label in d['pred_labels']
#         ])
#         for d in pred_dicts
#     ]

#     # print(f"Pred Boxes: {all_pred_boxes}")  # 追加
#     # print(f"Pred Scores: {all_pred_scores}")  # 追加
#     # print(f"Pred Labels: {all_pred_labels}")  # 追加

#     # for d in pred_dicts:
#     #     print(f"Raw Pred Labels (Before Mapping): {d['pred_labels'].cpu().numpy()}")
#     # print(f"Pred Labels (Mapped to KITTI): {all_pred_labels.cpu().numpy()}")  # 追加
    
#     # all_gt_boxes = torch.cat([d['gt_boxes'] for d in recall_dicts if 'gt_boxes' in d and d['gt_boxes'] is not None])
#     # all_gt_labels = torch.cat([
#     #     torch.tensor([KITTI_CLASS_IDS[MAP_CLASS_TO_KITTI[label]]]) 
#     #     for d in recall_dicts for label in d['gt_classes']
#     # ])
#     all_gt_boxes = [d['gt_boxes'] for d in recall_dicts if 'gt_boxes' in d and d['gt_boxes'] is not None]
#     all_gt_labels = [
#         torch.tensor([
#             KITTI_CLASS_IDS[MAP_CLASS_TO_KITTI[label]]
#             for label in d['gt_classes']
#         ])
#         for d in recall_dicts
#     ]

#     # print(f"GT Boxes: {all_gt_boxes}")  # 追加
#     # print(f"GT Labels: {all_gt_labels}")  # 追加

#     # for d in recall_dicts:
#     #     print(f"Raw GT Labels (Before Mapping): {d['gt_classes']}")
#     # print(f"GT Labels (Mapped to KITTI): {all_gt_labels.cpu().numpy()}")  # 追加

#     # truck_mask = (all_pred_labels == 2)
#     # print("Truck Pred Labels:", all_pred_labels[truck_mask].cpu().numpy())
#     # print("Truck GT Labels:", all_gt_labels[all_gt_labels == 2].cpu().numpy())
#     # print("Truck Pred Scores:", all_pred_scores[truck_mask].cpu().numpy())

#     if range_limits is not None:
#         # print(f"GT Before Filtering: {all_gt_boxes.shape}")  # 追加
#         all_gt_boxes, all_gt_labels = filter_gt_boxes_within_range(all_gt_boxes, all_gt_labels, range_limits)
#         # print(f"GT After Filtering: {all_gt_boxes.shape}")  # 追加

#     # logger = common_utils.create_logger()
#     # logger.info(f'GT Before Filtering: {sum(len(d["gt_boxes"]) for d in recall_dicts)}')
#     # logger.info(f'GT After Filtering: {sum(len(filter_gt_boxes_within_range(d["gt_boxes"], d["gt_classes"], range_limits)) for d in recall_dicts)}')

#     # クラスごとのnum_gtを計算
#     num_gt = {}
#     for cls_id in set(all_gt_labels.cpu().numpy()):
#         num_gt[cls_id] = (all_gt_labels == cls_id).sum().item()

#     # クラスごとのgt_boxesを取得
#     gt_boxes_by_class = {}
#     for cls_id in set(all_gt_labels.cpu().numpy()):
#         gt_boxes_by_class[cls_id] = all_gt_boxes[all_gt_labels == cls_id]

#     # **GT を GPU に移動**
#     # if all_gt_boxes.numel() > 0 and not all_gt_boxes.is_cuda:
#     #     all_gt_boxes = all_gt_boxes.cuda()
#     if gt_boxes_by_class and not all_gt_boxes.is_cuda:
#         for cls_id in gt_boxes_by_class:
#             gt_boxes_by_class[cls_id] = gt_boxes_by_class[cls_id].cuda()
    
#     for cls_id in set(all_pred_labels.cpu().numpy()):
#         print(f"Computing AP for Class: {cls_id}")  # 追加
#         class_ap[cls_id] = {}

#         for iou_thresh in iou_thresholds:
#             print(f"Computing AP for IoU Threshold: {iou_thresh}")  # 追加

#             mask = all_pred_labels == cls_id
#             pred_boxes = all_pred_boxes[mask]
#             pred_scores = all_pred_scores[mask]

#             # print(f"Pred Labels Before compute_tp_fp: {all_pred_labels.cpu().numpy()}")  # 追加
#             # print(f"GT Labels Before compute_tp_fp: {all_gt_labels.cpu().numpy()}")  # 追加

#             # tp, fp, scores = compute_tp_fp(pred_boxes, pred_scores, all_gt_boxes, iou_thresh, score_thresh)
#             tp, fp, scores = compute_tp_fp(pred_boxes, pred_scores, gt_boxes_by_class[cls_id], iou_thresh, score_thresh)

#             # # Truck (2) のデバッグ情報を出力
#             # if cls_id == 2:
#             #     truck_mask = (all_pred_labels == 2)
#             #     # print("IoUs for Truck:", max_ious[truck_mask].cpu().numpy() if 'max_ious' in locals() else "No IoUs calculated")
#             #     print("Pred Boxes for Truck:", pred_boxes.cpu().numpy())
#             #     print("Pred Scores for Truck:", pred_scores.cpu().numpy())
#             #     print("GT Boxes for Truck:", all_gt_boxes[all_gt_labels == 2].cpu().numpy())

#             # precision, recall = compute_precision_recall(tp, fp, scores, num_gt)
#             print(f"Class {cls_id}, IoU {iou_thresh}: num_gt={num_gt[cls_id]}")
#             precision, recall = compute_precision_recall(tp, fp, scores, num_gt[cls_id])
#             # print(f"Class {cls_id}, IoU {iou_thresh}: TP={tp}, FP={fp}, Scores={pred_scores}")
#             # print(f"Class {cls_id}, IoU {iou_thresh}: Precision={precision}, Recall={recall}")
#             class_ap[cls_id][f'AP_{iou_thresh}'] = compute_ap(precision, recall)

#     map_results = {f'mAP_{iou}': 0 for iou in iou_thresholds}
#     for iou in iou_thresholds:
#         ap_values = [class_ap[cls][f'AP_{iou}'] for cls in class_ap if f'AP_{iou}' in class_ap[cls]]
#         map_results[f'mAP_{iou}'] = sum(ap_values) / len(ap_values) if ap_values else 0.0

#     return class_ap, map_results

def load_gt_boxes(label_file):
    """
    Load ground truth boxes from a KITTI-style label file.
    """
    gt_boxes = []
    gt_classes = []
    
    with open(label_file, 'r') as f:
        lines = f.readlines()
        for line in lines:
            values = line.split()
            class_name = values[0]  # Class name
            h, w, l = float(values[8]), float(values[9]), float(values[10])  # height, width, length
            x, y, z = float(values[11]), float(values[12]), float(values[13])  # center coordinates
            yaw = float(values[14])  # rotation
            
            gt_boxes.append([x, y, z, l, w, h, yaw])
            gt_classes.append(class_name)
    
    gt_boxes_tensor = torch.tensor(gt_boxes, dtype=torch.float32)
    # print(f"Loaded GT Boxes: {gt_boxes_tensor.shape}, Classes: {gt_classes}")  # 追加

    return gt_boxes_tensor, gt_classes

def filter_gt_boxes_within_range(gt_boxes, gt_classes, range_limits):
    """ GT のバウンディングボックスを指定範囲内にフィルタリング """
    x_min, y_min, z_min, x_max, y_max, z_max = range_limits
    
    mask = (
        (gt_boxes[:, 0] >= x_min) & (gt_boxes[:, 0] <= x_max) &
        (gt_boxes[:, 1] >= y_min) & (gt_boxes[:, 1] <= y_max) &
        (gt_boxes[:, 2] >= z_min) & (gt_boxes[:, 2] <= z_max)
    )
    
    return gt_boxes[mask], gt_classes[mask]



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
            points_1 = np.fromfile(self.sample_file_list[index], dtype=np.float32).reshape(-1, 4)
            points_2 = np.fromfile(Path(str(self.sample_file_list[index]).replace("-1", "-2")), dtype=np.float32).reshape(-1, 4)
        elif self.ext == '.npy':
            points = np.load(self.sample_file_list[index])
        else:
            raise NotImplementedError

        input_dict = {
            'points_1': points_1,
            'points_2': points_2,
            'frame_id': index,
        }

        data_dict = self.prepare_data(data_dict=input_dict)
        return data_dict


def parse_config():
    parser = argparse.ArgumentParser(description='arg parser')
    parser.add_argument('--cfg_file', type=str, default='cfgs/kitti_models/second.yaml',
                        help='specify the config for demo')
    parser.add_argument('--data_path', type=str, default='demo_data',
                        help='specify the point cloud data file or directory')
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
    logger.info(f'Total number of samples: \t{len(demo_dataset)}')

    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=demo_dataset)
    model.load_params_from_file(filename=args.ckpt, logger=logger, to_cpu=True)
    model.cuda()
    model.eval()

    all_pred_dicts = []
    all_recall_dicts = []

    with torch.no_grad():
        for idx, data_dict in enumerate(demo_dataset):
            logger.info(f'Visualized sample index: \t{idx + 1}')
            data_dict = demo_dataset.collate_batch([data_dict])
            load_data_to_gpu(data_dict)
            pred_dicts, recall_dicts = model.forward(data_dict)

            # # pred_dictsを出力
            # print("pred_dicts")
            # print(pred_dicts)

            # print(f"Predictions for sample {idx + 1}: {pred_dicts}")
            # print(f"GTs for sample {idx + 1}: {recall_dicts}")

            # GT の読み込み
            label_file = str(demo_dataset.sample_file_list[idx]).replace(".bin", ".txt").replace("velodyne/-1", "label")
            gt_boxes, gt_classes = load_gt_boxes(label_file)

            # print(f"GT Boxes: {gt_boxes.shape}, Classes: {gt_classes}")

            # if gt_boxes.shape[0] > 0:
            #     print(f"GT X Range: {gt_boxes[:, 0].min()} to {gt_boxes[:, 0].max()}")
            #     print(f"GT Y Range: {gt_boxes[:, 1].min()} to {gt_boxes[:, 1].max()}")
            #     print(f"GT Z Range: {gt_boxes[:, 2].min()} to {gt_boxes[:, 2].max()}")

            # AP 計算用にリストへ格納
            for pred_dict in pred_dicts:
                all_pred_dicts.append(pred_dict)

            # # 予測ボックスのyawを確認
            # for pred_dict in pred_dicts:
            #     pred_boxes = pred_dict['pred_boxes']
            #     yaw = pred_boxes[:, 6]
            #     print(f"Yaw: {yaw}")

            recall_dict = {'gt_boxes': gt_boxes, 'gt_classes': gt_classes, 'gt': len(gt_boxes)}
            all_recall_dicts.append(recall_dict)

            # Open3D で可視化
            visualize_boxes_open3d(
                pred_dicts[0]['pred_boxes'].cpu().numpy(),
                gt_boxes.cpu().numpy(),
                data_dict['points_1'].cpu().numpy(),
                data_dict['points_2'].cpu().numpy()
            )

            # V.draw_scenes(
            #     points=data_dict['points'][:, 1:], ref_boxes=pred_dicts[0]['pred_boxes'],
            #     ref_scores=pred_dicts[0]['pred_scores'], ref_labels=pred_dicts[0]['pred_labels']
            # )

            # if not OPEN3D_FLAG:
            #     mlab.show(stop=True)

    # メモリ解放
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()

    # print("All Predictions:", all_pred_dicts)
    # print("All GTs:", all_recall_dicts)

    # AP 計算
    if all_pred_dicts and all_recall_dicts:
        logger.info('Calculating AP...')
        ap_results, map_results = evaluate_ap(
            all_pred_dicts, all_recall_dicts, iou_thresholds=[0.3, 0.5, 0.7], score_thresh=0.1
        )
        logger.info(f'AP Results: {ap_results}')
        logger.info(f'mAP Results: {map_results}')

    logger.info('Demo done.')


if __name__ == '__main__':
    main()
