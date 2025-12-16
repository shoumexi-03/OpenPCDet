import argparse
import numpy as np

def load_bin(bin_path):
    points = np.fromfile(bin_path, dtype=np.float32)
    points = points.reshape(-1, 4)
    return points

def load_labels(label_path):
    labels = []
    with open(label_path, 'r') as f:
        for line in f:
            labels.append(line.strip().split())
    return labels

def filter_points(points, pc_range):
    x_min, y_min, z_min, x_max, y_max, z_max = pc_range
    mask = (
        (points[:, 0] >= x_min) & (points[:, 0] <= x_max) &
        (points[:, 1] >= y_min) & (points[:, 1] <= y_max) &
        (points[:, 2] >= z_min) & (points[:, 2] <= z_max)
    )
    return points[mask]

def main():
    parser = argparse.ArgumentParser(description='Visualize two bin files and optional label files with range filter')
    parser.add_argument('--bin1', type=str, required=True, help='Path to first bin file')
    parser.add_argument('--bin2', type=str, required=True, help='Path to second bin file')
    # ラベルファイルは 1 つだけ使う想定: --label
    parser.add_argument('--label', type=str, default=None, help='Path to label file (optional, single file)')
    parser.add_argument('--range', type=float, nargs=6, required=True, metavar=('x_min','y_min','z_min','x_max','y_max','z_max'), help='Point cloud range')
    args = parser.parse_args()

    import open3d as o3d

    points1 = load_bin(args.bin1)
    points2 = load_bin(args.bin2)
    # ラベルは単一ファイルを用いる。points1（および必要なら同一ラベルを points2 に対応付け）
    labels1 = load_labels(args.label) if args.label is not None else []
    labels2 = []

    # 範囲フィルタ適用
    pc_range = args.range
    points1 = filter_points(points1, pc_range)
    points2 = filter_points(points2, pc_range)

    # demo_20241204.py と同じ座標変換を 2つ目の点群に適用する
    transform_matrix = np.array([
        [-7.76033938e-01,  6.30395445e-01,  1.62980686e-02,  3.70604252e+01],
        [-6.28552900e-01, -7.75314141e-01,  6.10074928e-02,  7.68650390e+00],
        [ 5.11275041e-02,  3.71212911e-02,  9.97927931e-01, -6.12326037e-01],
        [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]
    ])

    # points2 は (N,4) フォーマット (x,y,z,intensity) を想定。xyz を変換して置き換える。
    if points2.shape[0] > 0:
        pts_xyz = points2[:, :3].astype(np.float32)
        pts_hom = np.hstack((pts_xyz, np.ones((pts_xyz.shape[0], 1), dtype=np.float32)))
        pts_trans = (transform_matrix @ pts_hom.T).T[:, :3].astype(np.float32)
        points2[:, :3] = pts_trans

    print(f'First points: {points1.shape[0]}, Second points: {points2.shape[0]}')

    geometries = []

    # 1つ目の点群（灰色）
    pcd1 = o3d.geometry.PointCloud()
    pcd1.points = o3d.utility.Vector3dVector(points1[:, :3])
    colors1 = np.tile([0.5, 0.5, 0.5], (points1.shape[0], 1))
    pcd1.colors = o3d.utility.Vector3dVector(colors1)
    geometries.append(pcd1)

    # 2つ目の点群（青）
    pcd2 = o3d.geometry.PointCloud()
    pcd2.points = o3d.utility.Vector3dVector(points2[:, :3])
    colors2 = np.tile([0.0, 0.0, 1.0], (points2.shape[0], 1))
    pcd2.colors = o3d.utility.Vector3dVector(colors2)
    geometries.append(pcd2)

    # ラベル表示ヘルパー
    def add_labels(labels, box_color, point_color):
        label_points = []
        label_boxes = []
        for label in labels:
            try:
                # label はトークン配列。先頭がクラス名（文字列）の場合は KITTI 形式を想定してパースする
                # KITTI 形式の主要フィールド位置: [0]=type, [8]=height, [9]=width, [10]=length, [11]=x, [12]=y, [13]=z, [14]=rotation_y
                x = y = z = dx = dy = dz = heading_angle = None
                # 先頭トークンが数値に変換できるか確認
                is_numeric_first = False
                try:
                    float(label[0])
                    is_numeric_first = True
                except Exception:
                    is_numeric_first = False

                if not is_numeric_first and len(label) >= 15:
                    # KITTI ライクなフォーマット
                    h = float(label[8])
                    w = float(label[9])
                    l = float(label[10])
                    x = float(label[11])
                    y = float(label[12])
                    z = float(label[13])
                    heading_angle = float(label[14])
                    # extent を (length, width, height) の順で与える
                    dx, dy, dz = l, w, h
                else:
                    # 既存の簡易フォーマット (x,y,z,dx,dy,dz,heading, ...)
                    if len(label) >= 7:
                        x = float(label[0])
                        y = float(label[1])
                        z = float(label[2])
                        dx = float(label[3])
                        dy = float(label[4])
                        dz = float(label[5])
                        heading_angle = float(label[6])
                    else:
                        continue

                label_points.append([x, y, z])
                box = o3d.geometry.OrientedBoundingBox()
                box.center = [x, y, z]
                box.extent = [dx, dy, dz]
                box.color = box_color
                # get_rotation_matrix_from_axis_angle はベクトル軸角表現。ここでは z 軸回転を使う（既存挙動との互換）
                box.R = o3d.geometry.get_rotation_matrix_from_axis_angle([0, 0, heading_angle])
                label_boxes.append(box)
            except Exception:
                continue
        if label_points:
            label_pcd = o3d.geometry.PointCloud()
            label_pcd.points = o3d.utility.Vector3dVector(np.array(label_points))
            label_pcd.colors = o3d.utility.Vector3dVector(np.tile(point_color, (len(label_points),1)))
            geometries.append(label_pcd)
        if label_boxes:
            geometries.extend(label_boxes)

    # ラベル1（赤）、ラベル2（黄）
    if labels1:
        add_labels(labels1, box_color=[1,0,0], point_color=[1,0,0])
    if labels2:
        add_labels(labels2, box_color=[1,1,0], point_color=[1,1,0])

    # 範囲ボックス表示（緑線）
    x_min, y_min, z_min, x_max, y_max, z_max = args.range
    corners = np.array([
        [x_min, y_min, z_min],
        [x_max, y_min, z_min],
        [x_max, y_max, z_min],
        [x_min, y_max, z_min],
        [x_min, y_min, z_max],
        [x_max, y_min, z_max],
        [x_max, y_max, z_max],
        [x_min, y_max, z_max],
    ])
    lines = [
        [0,1],[1,2],[2,3],[3,0],
        [4,5],[5,6],[6,7],[7,4],
        [0,4],[1,5],[2,6],[3,7]
    ]
    range_box = o3d.geometry.LineSet()
    range_box.points = o3d.utility.Vector3dVector(corners)
    range_box.lines = o3d.utility.Vector2iVector(lines)
    range_box.colors = o3d.utility.Vector3dVector([[0,1,0]]*len(lines))
    geometries.append(range_box)

    # xyz軸の表示（座標原点に長さ5の軸）
    axis = o3d.geometry.TriangleMesh.create_coordinate_frame(size=5.0, origin=[0,0,0])
    geometries.append(axis)

    o3d.visualization.draw_geometries(geometries)


if __name__ == '__main__':
    main()
