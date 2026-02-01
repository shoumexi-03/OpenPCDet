import argparse
import glob
from pathlib import Path
import time
import socket
import threading
import csv

from sparseconv_pb2 import SparseConvTensorProto
from pcdet.utils.spconv_utils import replace_feature, spconv

import open3d as o3d
# try:
#     import open3d
#     from visual_utils import open3d_vis_utils as V
#     OPEN3D_FLAG = True
# except:
#     import mayavi.mlab as mlab
#     from visual_utils import visualize_utils as V
#     OPEN3D_FLAG = False

import numpy as np
import torch
import zlib

from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import DatasetTemplate
from pcdet.models import build_network, load_data_to_gpu
from pcdet.utils import common_utils

chunk_size = 1024 * 1024
CLIENT_NUM = 2

def visualize_boxes_open3d(pred_boxes, gt_boxes=None, points_1=None, points_2=None):
    vis = o3d.visualization.Visualizer()
    window_created = vis.create_window()
    print(f"Window created: {window_created}")

    while not window_created:
        print("Window creation failed.")
        window_created = vis.create_window

    if window_created is None:
        print("Window creation failed.")

    # 予測ボックス (赤)
    for box in pred_boxes:
        center = np.array(box[:3])  # (x, y, z)
        extent = np.array([box[3], box[4], box[5]])  # (l, w, h)
        yaw = box[6]  # 回転角度

        obb = o3d.geometry.OrientedBoundingBox(center, o3d.geometry.get_rotation_matrix_from_xyz((0, 0, yaw)), extent)
        obb.color = (1, 0, 0)  # 赤色
        vis.add_geometry(obb)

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

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points_2_transformed)
        pcd.colors = o3d.utility.Vector3dVector(np.tile([1, 0.5, 0], (points_2.shape[0], 1))) # オレンジ色
        vis.add_geometry(pcd)

    vis.run()
    vis.destroy_window()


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
    # 評価結果を保存するCSVファイルのパス(時間用とデータサイズ用)
    parser.add_argument('--time_file', type=str, default='time_result.csv', help='specify the path of time result file')
    # parser.add_argument('--size_file', type=str, default='size_result.csv', help='specify the path of size result file')

    args = parser.parse_args()

    cfg_from_yaml_file(args.cfg_file, cfg)

    return args, cfg


def main():
    args, cfg = parse_config()
    logger = common_utils.create_logger()
    logger.info('-----------------Quick Demo of OpenPCDet-------------------------')

    # 評価結果を保存するCSVファイルを作成
    # 出力ディレクトリとファイル名を作成（/home/nogu/OpenPCDet/output/time/<cfg_basename>_server_*.csv）
    output_dir = Path('/home/nogu/OpenPCDet/output/time')
    output_dir.mkdir(parents=True, exist_ok=True)
    cfg_basename = Path(args.cfg_file).stem
    server_time_csv = output_dir / f"{cfg_basename}.csv"

    # 時間用ヘッダ（存在しなければ作成）
    if not server_time_csv.exists():
        try:
            with open(server_time_csv, mode='w', newline='') as file:
                writer = csv.writer(file)
                # writer.writerow(["シーン処理時間[ms]", "デシリアライズ時間(points_1)[ms]", "デシリアライズ時間(points_2)[ms]", "サーバモデル処理時間[ms]", "復元処理時間[ms]", "統合処理時間[ms]", "同期終了時刻[Unix epoch]"])
                writer.writerow(["シーン処理時間[ms]", "デシリアライズ時間(points_1)[ms]", "デシリアライズ時間(points_2)[ms]", "サーバモデル処理時間[ms]", "統合処理時間[ms]", "同期終了時刻[Unix epoch]"])
        except Exception:
            pass

    demo_dataset = DemoDataset(
        dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, training=False,
        root_path=Path(args.data_path), ext=args.ext, logger=logger
    )
    logger.info(f'Total number of samples: \t{len(demo_dataset)}')

    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=demo_dataset)
    model.load_params_from_file(filename=args.ckpt, logger=logger, to_cpu=True)
    model.cuda()
    model.eval()

    # --- 単純化: 受信は model.forward(conn1, conn2) に任せる ---
    with torch.no_grad():
        # サーバーのソケットを作成
        server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        port = 50000
        while True:
            try:
                # server_socket.bind(("localhost", port))
                server_socket.bind(("0.0.0.0", port))
                print(f"サーバーのポート番号：{port}")
                break
            except OSError:
                port += 1

        server_socket.listen(CLIENT_NUM)
        print("サーバーが待機中...")

        # クライアントを accept
        client_sockets = [None] * CLIENT_NUM
        for i in range(CLIENT_NUM):
            client_socket, addr = server_socket.accept()
            print(f"接続されました：{addr}")
            # idxは、ポート番号が50000から5刻み
            idx = (addr[1] - 50000) // 5
            idx = max(0, min(idx, CLIENT_NUM-1))
            print(f"idx: {idx}")
            client_sockets[idx] = client_socket

        # 各クライアントからデータ数を受信
        num_data_list = []
        for i, sock in enumerate(client_sockets):
            num_data_bytes = sock.recv(4)
            num_data = int.from_bytes(num_data_bytes, 'big')
            num_data_list.append(num_data)
            print(f"クライアント{i}からデータ数を受信しました：{num_data}")

        # 全クライアントで一致していることを確認
        assert all(n == num_data_list[0] for n in num_data_list)
        num_data = num_data_list[0]

        all_start_time = time.perf_counter()

        for idx in range(num_data):
            logger.info(f'Visualized sample index: \t{idx + 1}')

            # 両クライアントに開始通知
            for sock in client_sockets:
                try:
                    sock.sendall(b"S")
                except Exception:
                    pass

            print("処理開始")

            # model.forward が受信→復元→処理→ACK を行う想定
            pred_dicts, recall_dicts, per_edge_info, server_time_list = model.forward(client_sockets[0], client_sockets[1])

            server_end_time = time.perf_counter()
            synchrone_end_time = time.time()

            # server_start_time, end_all_deserialize_time, decompression_end_time, integration_end_time = server_time_list
            server_start_time, end_all_deserialize_time, integration_end_time = server_time_list

            # 各種時間を計算(ms)
            server_scene_elapsed_time = (server_end_time - server_start_time) * 1000.0
            deserealize_1_elapsed_time = per_edge_info.get('x_conv1_points_1', {}).get('deserialize_time_ms', 0)
            deserealize_2_elapsed_time = per_edge_info.get('x_conv1_points_2', {}).get('deserialize_time_ms', 0)
            server_model_elapsed_time = (server_end_time - end_all_deserialize_time) * 1000.0
            # decompression_elapsed_time = (decompression_end_time - end_all_deserialize_time) * 1000.0
            # integration_elapsed_time = (integration_end_time - decompression_end_time) * 1000.0
            integration_elapsed_time = (integration_end_time - end_all_deserialize_time) * 1000.0

            # データサイズ取得
            data_size_1 = per_edge_info.get('x_conv1_points_1', {}).get('data_size', 0)
            data_size_2 = per_edge_info.get('x_conv1_points_2', {}).get('data_size', 0)

            # 追加: デシリアライズが揃った後から終了までの時間（ms）を計算
            try:
                post_deserialize_to_end_ms_1 = server_end_time * 1000.0 - (end_all_deserialize_time * 1000.0)
            except Exception:
                post_deserialize_to_end_ms_1 = None

            # CSV に出力
            try:
                with open(server_time_csv, mode="a", newline="") as file:
                    writer = csv.writer(file)
                    # writer.writerow([server_scene_elapsed_time, deserealize_1_elapsed_time, deserealize_2_elapsed_time, server_model_elapsed_time, decompression_elapsed_time, integration_elapsed_time, synchrone_end_time])
                    writer.writerow([server_scene_elapsed_time, deserealize_1_elapsed_time, deserealize_2_elapsed_time, server_model_elapsed_time, integration_elapsed_time, synchrone_end_time])
            except Exception:
                pass

            # ターミナル出力（タイミング）
            # print(f"[TIMING-SERVER] scene_ms={server_scene_elapsed_time} deserialize1_ms={deserealize_1_elapsed_time} deserialize2_ms={deserealize_2_elapsed_time} post_deserialize_to_end_ms={post_deserialize_to_end_ms_1} server_model_ms={server_model_elapsed_time} decompression_ms={decompression_elapsed_time} integration_ms={integration_elapsed_time} sync_end_time={synchrone_end_time}")
            print(f"[TIMING-SERVER] scene_ms={server_scene_elapsed_time} deserialize1_ms={deserealize_1_elapsed_time} deserialize2_ms={deserealize_2_elapsed_time} post_deserialize_to_end_ms={post_deserialize_to_end_ms_1} server_model_ms={server_model_elapsed_time} integration_ms={integration_elapsed_time} sync_end_time={synchrone_end_time}")

            # 日本語でわかりやすく出力
            try:
                print(f"サーバ: シーン処理時間: {server_scene_elapsed_time} ms")
                print(f"サーバ: デシリアライズ時間 (points_1): {deserealize_1_elapsed_time} ms")
                print(f"サーバ: デシリアライズ時間 (points_2): {deserealize_2_elapsed_time} ms")
                print(f"サーバ: モデル処理時間 (デシリアライズ完了後〜終了): {server_model_elapsed_time} ms")
                print(f"サーバ: デシリアライズ完了→終了時間: {post_deserialize_to_end_ms_1} ms")
                # print(f"サーバ: 復元処理時間: {decompression_elapsed_time} ms")
                print(f"サーバ: 統合処理時間: {integration_elapsed_time} ms")
                print(f"サーバ: 同期終了時刻 (Unix epoch): {synchrone_end_time}")
                print(f"サーバ: 中間データサイズ(points_1): {data_size_1} byte")
                print(f"サーバ: 中間データサイズ(points_2): {data_size_2} byte")
            except Exception:
                pass

            print(f"シーン処理時間：{server_scene_elapsed_time} [ms]")

            # 少し待機
            time.sleep(0.5)

        # ソケットクローズ
        for sock in client_sockets:
            try:
                sock.close()
            except Exception:
                pass
        server_socket.close()

    all_end_time = time.perf_counter()
    elapsed_time = all_end_time - all_start_time

    print(f"処理時間：{elapsed_time}")
    logger.info('Demo done.')


if __name__ == '__main__':
    main()
