"""
Open3d visualization tool box
Written by Jihan YANG
All rights preserved from 2021 - present.
"""
import open3d
import torch
import matplotlib
import numpy as np

# kitti
# box_colormap = [
#     [1, 1, 1],
#     [0, 1, 0],
#     [0, 1, 1],
#     [1, 1, 0],
# ]

# A9-Dataset
box_colormap = [
    (1, 0, 0),  # 赤
    (0, 1, 0),  # 緑
    (0, 0, 1),  # 青
    (1, 1, 0),  # 黄色
    (1, 0, 1),  # マゼンタ
    (0, 1, 1),  # シアン
    (0.5, 0.5, 0.5),  # グレー
    (1, 0.5, 0),  # オレンジ
    (0, 0.5, 1),  # 水色
]


def get_coor_colors(obj_labels):
    """
    Args:
        obj_labels: 1 is ground, labels > 1 indicates different instance cluster

    Returns:
        rgb: [N, 3]. color for each point.
    """
    colors = matplotlib.colors.XKCD_COLORS.values()
    max_color_num = obj_labels.max()

    color_list = list(colors)[:max_color_num+1]
    colors_rgba = [matplotlib.colors.to_rgba_array(color) for color in color_list]
    label_rgba = np.array(colors_rgba)[obj_labels]
    label_rgba = label_rgba.squeeze()[:, :3]

    return label_rgba


def draw_scenes(points_1, points_2, gt_boxes=None, ref_boxes=None, ref_labels=None, ref_scores=None, point_colors=None, draw_origin=True):
    if isinstance(points_1, torch.Tensor):
        points_1 = points_1.cpu().numpy()
    if isinstance(points_2, torch.Tensor):
        points_2 = points_2.cpu().numpy()
    if isinstance(gt_boxes, torch.Tensor):
        gt_boxes = gt_boxes.cpu().numpy()
    if isinstance(ref_boxes, torch.Tensor):
        ref_boxes = ref_boxes.cpu().numpy()

    vis = open3d.visualization.Visualizer()
    vis.create_window()

    vis.get_render_option().point_size = 3.0
    # vis.get_render_option().background_color = np.zeros(3)
    vis.get_render_option().background_color = np.ones(3)

    # draw origin
    if draw_origin:
        axis_pcd = open3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0, origin=[0, 0, 0])
        vis.add_geometry(axis_pcd)

    # pts = open3d.geometry.PointCloud()
    # pts.points = open3d.utility.Vector3dVector(points[:, :3])
    pts_1 = open3d.geometry.PointCloud()
    pts_1.points = open3d.utility.Vector3dVector(points_1[:, :3])
    pts_2 = open3d.geometry.PointCloud()
    pts_2.points = open3d.utility.Vector3dVector(points_2[:, :3])

    # vis.add_geometry(pts)
    vis.add_geometry(pts_1)
    vis.add_geometry(pts_2)
    # if point_colors is None:
    #     pts.colors = open3d.utility.Vector3dVector(np.ones((points.shape[0], 3)))
    # else:
    #     pts.colors = open3d.utility.Vector3dVector(point_colors)
    pts_1.colors = open3d.utility.Vector3dVector([[1, 0, 0] for _ in range(points_1.shape[0])])
    pts_2.colors = open3d.utility.Vector3dVector([[0, 1, 0] for _ in range(points_2.shape[0])])

    if gt_boxes is not None:
        vis = draw_box(vis, gt_boxes, (0, 0, 1))

    if ref_boxes is not None:
        # vis = draw_box(vis, ref_boxes, color=(1, 0.5, 0), labels=ref_labels, scores=ref_scores)
        vis = draw_box(vis, ref_boxes, color=(0, 0, 1), labels=ref_labels, scores=ref_scores)

    vis.run()
    vis.destroy_window()


def draw_scenes_with_labels(points, gt_boxes=None, ref_boxes=None, ref_labels=None, ref_scores=None, point_colors=None, draw_origin=True):
    """
    点群とボックスをOpen3Dで可視化します。
    """
    if isinstance(points, torch.Tensor):
        points = points.cpu().numpy()
    if isinstance(gt_boxes, torch.Tensor):
        gt_boxes = gt_boxes.cpu().numpy()
    if isinstance(ref_boxes, torch.Tensor):
        ref_boxes = ref_boxes.cpu().numpy()

    # Open3DのVisualizerを初期化
    vis = open3d.visualization.Visualizer()
    vis.create_window()

    # 表示オプション設定
    vis.get_render_option().point_size = 1.0
    vis.get_render_option().background_color = np.zeros(3)

    # 原点の座標軸を描画
    if draw_origin:
        axis_pcd = open3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0, origin=[0, 0, 0])
        vis.add_geometry(axis_pcd)

    # 点群を追加
    pts = open3d.geometry.PointCloud()
    pts.points = open3d.utility.Vector3dVector(points[:, :3])

    if point_colors is None:
        pts.colors = open3d.utility.Vector3dVector(np.ones((points.shape[0], 3)) * 0.5)  # グレー色
    else:
        pts.colors = open3d.utility.Vector3dVector(point_colors)

    vis.add_geometry(pts)

    # GTボックスを描画 (青色)
    if gt_boxes is not None:
        vis = draw_box(vis, gt_boxes, color=(0, 0, 1))  # 青色

    # Refボックスを描画 (緑色)
    if ref_boxes is not None:
        # vis = draw_box(vis, ref_boxes, color=(1, 0.5, 0), labels=ref_labels, scores=ref_scores)  # 見やすいオレンジ色
        vis = draw_box(vis, ref_boxes, color=(0, 0, 1), labels=ref_labels, scores=ref_scores)  # 緑色

    # 描画を実行
    vis.run()
    vis.destroy_window()

def draw_box(vis, boxes, color=(1, 0, 0), labels=None, scores=None):
    """
    可視化用に3Dボックスを描画する。
    boxes: ボックスの座標リスト (N, 7) または (N, 8)
    color: ボックスの色 (R, G, B)
    labels: ボックスのラベル (オプション)
    scores: ボックスのスコア (オプション)
    """
    import open3d
    for i, box in enumerate(boxes):
        # ボックスのコーナーを計算
        box_corners = compute_box_corners(box)  # 必要に応じて別の関数で計算

        # ボックスの線を作成
        box_lines = [
            [0, 1], [1, 2], [2, 3], [3, 0],  # 底面
            [4, 5], [5, 6], [6, 7], [7, 4],  # 上面
            [0, 4], [1, 5], [2, 6], [3, 7]   # 垂直方向
        ]
        line_set = open3d.geometry.LineSet(
            points=open3d.utility.Vector3dVector(box_corners),
            lines=open3d.utility.Vector2iVector(box_lines)
        )
        line_set.colors = open3d.utility.Vector3dVector([color for _ in box_lines])
        vis.add_geometry(line_set)

        # ラベルとスコアの表示
        if labels is not None or scores is not None:
            label_text = ""
            if labels is not None:
                label_text += str(labels[i])
            if scores is not None:
                label_text += f" ({scores[i]:.2f})"
            # if label_text:
            #     text_3d(vis, box[:3], label_text, color=color)  # 座標 (x, y, z) にテキストを描画

    return vis

def compute_box_corners(box):
    """
    ボックスの8つのコーナーを計算する。
    box: [x, y, z, l, w, h, ry] の形式
    """
    x, y, z, l, w, h, ry = box
    corners = np.array([
        [l / 2, w / 2, h / 2],
        [l / 2, -w / 2, h / 2],
        [-l / 2, -w / 2, h / 2],
        [-l / 2, w / 2, h / 2],
        [l / 2, w / 2, -h / 2],
        [l / 2, -w / 2, -h / 2],
        [-l / 2, -w / 2, -h / 2],
        [-l / 2, w / 2, -h / 2],
    ])
    # 回転を適用
    rotation_matrix = np.array([
        [np.cos(ry), -np.sin(ry), 0],
        [np.sin(ry), np.cos(ry), 0],
        [0, 0, 1]
    ])
    corners = np.dot(corners, rotation_matrix.T)
    corners += np.array([x, y, z])
    return corners

# def text_3d(vis, position, text, color=(1, 1, 1), font_size=10):
#     """
#     3D空間にテキストを描画する。
#     position: テキストの位置 (x, y, z)
#     text: 描画する文字列
#     color: テキストの色
#     font_size: フォントサイズ
#     """
#     import open3d.visualization.gui as gui
#     label = gui.Label(text)
#     label.color = gui.Color(*color)
#     label.font_size = font_size
#     vis.add_geometry(label)




def translate_boxes_to_open3d_instance(gt_boxes):
    """
             4-------- 6
           /|         /|
          5 -------- 3 .
          | |        | |
          . 7 -------- 1
          |/         |/
          2 -------- 0
    """
    center = gt_boxes[0:3]
    lwh = gt_boxes[3:6]
    axis_angles = np.array([0, 0, gt_boxes[6] + 1e-10])
    rot = open3d.geometry.get_rotation_matrix_from_axis_angle(axis_angles)
    box3d = open3d.geometry.OrientedBoundingBox(center, rot, lwh)

    line_set = open3d.geometry.LineSet.create_from_oriented_bounding_box(box3d)

    # import ipdb; ipdb.set_trace(context=20)
    lines = np.asarray(line_set.lines)
    lines = np.concatenate([lines, np.array([[1, 4], [7, 6]])], axis=0)

    line_set.lines = open3d.utility.Vector2iVector(lines)

    return line_set, box3d


# def draw_box(vis, gt_boxes, color=(0, 1, 0), ref_labels=None, score=None):
#     for i in range(gt_boxes.shape[0]):
#         line_set, box3d = translate_boxes_to_open3d_instance(gt_boxes[i])
#         if ref_labels is None:
#             line_set.paint_uniform_color(color)
#         else:
#             line_set.paint_uniform_color(box_colormap[ref_labels[i]])

#         vis.add_geometry(line_set)

#         # if score is not None:
#         #     corners = box3d.get_box_points()
#         #     vis.add_3d_label(corners[5], '%.2f' % score[i])
#     return vis
