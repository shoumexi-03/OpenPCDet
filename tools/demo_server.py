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

    # # グラウンドトゥルースボックス (緑)
    # for box in gt_boxes:
    #     center = np.array(box[:3])  # (x, y, z)
    #     extent = np.array([box[3], box[4], box[5]])  # (l, w, h)
    #     yaw = box[6]  # 回転角度

    #     obb = o3d.geometry.OrientedBoundingBox(center, o3d.geometry.get_rotation_matrix_from_xyz((0, 0, yaw)), extent)
    #     obb.color = (0, 1, 0)  # 緑色
    #     # vis.add_geometry(obb)

    # # 予測ボックス (赤)
    # for box in pred_boxes:
    #     line_set = create_lineset_from_obb(box, color=(1, 0, 0))  # 赤色
    #     vis.add_geometry(line_set)

    # # グラウンドトゥルースボックス (緑)
    # for box in gt_boxes:
    #     line_set = create_lineset_from_obb(box, color=(0, 1, 0))  # 緑色
    #     vis.add_geometry(line_set)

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
    parser.add_argument('--size_file', type=str, default='size_result.csv', help='specify the path of size result file')

    args = parser.parse_args()

    cfg_from_yaml_file(args.cfg_file, cfg)

    return args, cfg


def main():
    args, cfg = parse_config()
    logger = common_utils.create_logger()
    logger.info('-----------------Quick Demo of OpenPCDet-------------------------')

    # 評価結果を保存するCSVファイルを作成
    # 時間用
    with open(args.time_file, mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["シーン処理時間[ms]", "デシリアライズ時間(points_1)[ms]", "デシリアライズ時間(points_2)[ms]", "サーバモデル処理時間[ms]", "同期終了時刻"])

    # データサイズ用
    with open(args.size_file, mode="w", newline="") as file:
        writer = csv.writer(file)
        # 中間データサイズのみ
        writer.writerow(["中間データサイズ(points_1)[byte]", "中間データサイズ(points_2)[byte]"])

    demo_dataset = DemoDataset(
        dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, training=False,
        root_path=Path(args.data_path), ext=args.ext, logger=logger
    )
    logger.info(f'Total number of samples: \t{len(demo_dataset)}')

    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=demo_dataset)
    model.load_params_from_file(filename=args.ckpt, logger=logger, to_cpu=True)
    model.cuda()
    model.eval()

    received_data = [None] * CLIENT_NUM
    deserialize_time = [0] * CLIENT_NUM
    data_size = [0] * CLIENT_NUM
    data_lock = threading.Lock()
    events = {
        'num_data' : threading.Event(),
        'prepare': threading.Event(),
        'processing': threading.Event(),
        'start': threading.Event(),
        'end': threading.Event(),
    }

    def receive_data(device_id, client_socket):
        # 各クライアントからデータ数を受信
        num_data_bytes = client_socket.recv(4)
        num_data = int.from_bytes(num_data_bytes, 'big')
        num_data_list[device_id] = num_data
        print(f"クライアント{device_id}からデータ数を受信しました：{num_data}")
        # num_data_listのすべての要素が0の場合、events['num_data'].set()を実行
        if all(num_data_list):
            events['num_data'].set()
        
        # while True:
        for i in range(num_data):
            events['prepare'].wait()
            # print(f"[デバイス{device_id}]データ{i}の準備完了")
            # 各クライアントに開始を通知
            # print(f"[デバイス{device_id}]startの通知準備")
            events['start'].wait()
            client_socket.send(b"S")
            # print(f"[デバイス{device_id}]startの通知完了")

            # データを受信
            received_data_bytes = b""
            # i = 0
            while True:
                data_chunk = client_socket.recv(chunk_size)
                # print(f"[デバイス{device_id}]データ受信中{i}：{len(data_chunk)} bytes")
                # i += 1
                received_data_bytes += data_chunk
                if b"END_OF_DATA" in data_chunk:
                    break
            # END_OF_DATAを削除
            received_data_bytes = received_data_bytes[:-len(b"END_OF_DATA")]

            start_deserialize_time = time.perf_counter() # データ受信終了時刻
            print(f"[デバイス{device_id}]データ受信完了：{len(received_data_bytes)} bytes")

            # データをデシリアライズ
            tensor_proto = SparseConvTensorProto()
            tensor_proto.ParseFromString(received_data_bytes) # zlib圧縮でない場合
            # tensor_proto.ParseFromString(zlib.decompress(received_data_bytes)) # zlib圧縮の場合

            features = torch.tensor(np.frombuffer(tensor_proto.features, dtype=np.float32).reshape(-1, 16), device='cuda')
            indices = torch.tensor(np.frombuffer(tensor_proto.indices, dtype=np.int32).reshape(-1, 4), device='cuda')
            spatial_shape = np.array(tensor_proto.shape, dtype=np.int32)
            batch_size = tensor_proto.batch_size

            # featuresとindicesの数が一致しているか確認
            assert features.shape[0] == indices.shape[0]

            sparse_conv_tensor = spconv.SparseConvTensor(features, indices, spatial_shape, batch_size)

            with data_lock:
                received_data[device_id] = sparse_conv_tensor

                end_deserialize_time = time.perf_counter() # デシリアライズ終了時刻
                
                if all(received_data):
                    events['processing'].set()

            # シリアライズ時間を格納
            deserialize_time[device_id] = end_deserialize_time - start_deserialize_time

            # データサイズを格納
            data_size[device_id] = len(received_data_bytes)

            # 各クライアントに処理終了を通知
            events['end'].wait()
            client_socket.send(b"E")

            events['prepare'].clear()

        # ソケットを終了
        client_socket.close()

    
    with torch.no_grad():
        client_sockets = [None] * CLIENT_NUM
        threads = [None] * CLIENT_NUM
        num_data_list = [0] * CLIENT_NUM

        # print(f"client_sockets: {client_sockets}")

        # サーバーのソケットを作成
        server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        #server_socket.bind(("0.0.0.0", 50000))
        # server_socket.bind(("localhost", 50000))
        #すでに利用されているポート番号を指定した場合、50001, 50002...と順にポート番号を利用する
        port = 55000
        while True:
            try:
                # server_socket.bind(("localhost", port))
                server_socket.bind(("0.0.0.0", port))
                print(f"サーバーのポート番号：{port}")
                break
            except OSError:
                port += 1

        server_socket.listen(2)
        print("サーバーが待機中...")

        # スレッドを用いてクライアントとの通信を行う
        for i in range(CLIENT_NUM):
            client_socket, addr = server_socket.accept()
            print(f"接続されました：{addr}")
            # idxは、ポート番号が50000から5刻み
            idx = (addr[1] - 50000) // 5
            # idx = (addr[1] - 50000)
            print(f"idx: {idx}")
            client_sockets[idx] = client_socket
            thread = threading.Thread(target=receive_data, args=(idx, client_socket))
            thread.start()
            threads[idx] = thread

        # # 各クライアントからデータ数を受信
        # for i, client_socket in enumerate(client_sockets):
        #     num_data_bytes = client_socket.recv(4)
        #     num_data = int.from_bytes(num_data_bytes, 'big')
        #     print(f"クライアント{i+1}からデータ数を受信しました：{num_data}")

        # num_dataの受信が完了するまで待機
        events['num_data'].wait()

        # データ数が一致しているか確認
        assert all(num_data_list)
        num_data = num_data_list[0]

        # time_list = []
        # size_list = []
        all_start_time = time.perf_counter()

        for idx in range(num_data):
            logger.info(f'Visualized sample index: \t{idx + 1}')
            # eventsをリセット
            for event in events.values():
                event.clear()
            events['prepare'].set()

            pred_dicts, _, server_time_list = model.forward(events, received_data, data_lock)

            # # pred_dictsを出力
            # print("pred_dicts:")
            # print(pred_dicts)

            # サーバ処理終了時刻
            server_end_time = time.perf_counter()

            # 同期終了時刻
            synchrone_end_time = time.time()

            # クライアントに処理終了を通知
            events['end'].set()

            server_start_time, end_all_deserialize_time= server_time_list

            # 処理時間
            server_scene_elapsed_time = server_end_time - server_start_time # サーバのシーン処理時間(処理開始通知送信〜処理終了)
            deserealize_1_elapsed_time = deserialize_time[0] # デシリアライズ時間(受信終了〜デシリアライズ〜SparseConv生成)(クライアント1)
            deserealize_2_elapsed_time = deserialize_time[1] # デシリアライズ時間(受信終了〜デシリアライズ〜SparseConv生成)(クライアント2)
            server_model_elapsed_time = server_end_time - end_all_deserialize_time # サーバモデル処理時間(全デシリアライズ終了〜処理終了)

            # 全部msに変換
            server_scene_elapsed_time = server_scene_elapsed_time * 1000
            deserealize_1_elapsed_time = deserealize_1_elapsed_time * 1000
            deserealize_2_elapsed_time = deserealize_2_elapsed_time * 1000
            server_model_elapsed_time = server_model_elapsed_time * 1000

            # データサイズ
            data_size_1 = data_size[0] # クライアント1のデータサイズ
            data_size_2 = data_size[1] # クライアント2のデータサイズ

            # 結果をCSVファイルに保存
            # 時間用
            with open(args.time_file, mode="a", newline="") as file:
                writer = csv.writer(file)
                writer.writerow([server_scene_elapsed_time, deserealize_1_elapsed_time, deserealize_2_elapsed_time, server_model_elapsed_time, synchrone_end_time])
            # データサイズ用
            with open(args.size_file, mode="a", newline="") as file:
                writer = csv.writer(file)
                writer.writerow([data_size_1, data_size_2])

            # シーン処理時間をmsで表示
            print(f"シーン処理時間：{server_scene_elapsed_time} [ms]")

            received_data = [None] * CLIENT_NUM
            deserialize_time = [0] * CLIENT_NUM
            data_size = [0] * CLIENT_NUM

            # sleep
            time.sleep(0.5)

            # # Open3D で可視化
            # data_dict = demo_dataset[idx]
            # data_dict = demo_dataset.collate_batch([data_dict])
            # load_data_to_gpu(data_dict)
            # visualize_boxes_open3d(
            #     pred_boxes=pred_dicts[0]['pred_boxes'].cpu().numpy(),
            #     points_1=demo_dataset[idx]['points_1'],
            #     points_2=demo_dataset[idx]['points_2'],
            # )

            # # 可視化したい場合
            # # 予測結果を取得
            # pred_boxes = pred_dicts[0]['pred_boxes'].cpu().numpy()
            # pred_scores = pred_dicts[0]['pred_scores'].cpu().numpy()
            # pred_labels = pred_dicts[0]['pred_labels'].cpu().numpy()

            # selected_boxes = pred_boxes[pred_scores > 0.1]
            # selected_scores = pred_scores[pred_scores > 0.1]
            # selected_labels = pred_labels[pred_scores > 0.1]

            # # データを取得
            # data_dict = demo_dataset[idx]
            # data_dict = demo_dataset.collate_batch([data_dict])

            # # points_2の座標変換行列
            # transform_matrix = np.array([
            #     [-7.76033938e-01,  6.30395445e-01,  1.62980686e-02,  3.70604252e+01],
            #     [-6.28552900e-01, -7.75314141e-01,  6.10074928e-02,  7.68650390e+00],
            #     [ 5.11275041e-02,  3.71212911e-02,  9.97927931e-01, -6.12326037e-01],
            #     [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]
            # ])

            # # points_2 を box3d_lidar の座標系に変換
            # # points_2 = data_dict['points_2'].cpu().numpy()
            # points_2 = data_dict['points_2']
            # # points_2 = data_dict['raw_points_2'].cpu().numpy().squeeze(0)
            # # print(f"points_2 shape: {points_2.shape}")
            # points_2_batch_id = points_2[:, 0]
            # if points_2.shape[1] > 4:
            #     points_2_features = points_2[:, 4:].astype(np.float32) # Extract features
            # else:
            #     points_2_features = None
            # points_2_hom = np.hstack((points_2[:, 1:4], np.ones((points_2.shape[0], 1))))  # Convert to homogeneous coordinates
            # # points_2_transformed = (transform_matrix @ points_2_hom.T).T[:, :3].astype(np.float32)  # Apply transformation
            # points_2_transformed = np.dot(transform_matrix, points_2_hom.T).T[:, :3].astype(np.float32)
            # points_2_transformed = np.hstack((points_2_batch_id[:, None], points_2_transformed))
            # if points_2_features is not None:
            #     points_2_transformed = np.hstack((points_2_transformed, points_2_features))  # Concatenate features

            # # データの可視化
            # V.draw_scenes(
            #     points_1=data_dict['points_1'][:, 1:], points_2=points_2_transformed[:, 1:], ref_boxes=selected_boxes,
            #     ref_scores=selected_scores, ref_labels=selected_labels
            #     )

    #ソケットを終了
    while True:
        # 各client_socketのfileno()が-1かどうかを確認
        if all([client_socket.fileno() == -1 for client_socket in client_sockets]):
            break
        time.sleep(1)
    server_socket.close()
    
    all_end_time = time.perf_counter()
    elapsed_time = all_end_time - all_start_time
    
    print(f"処理時間：{elapsed_time}")
    logger.info('Demo done.')


if __name__ == '__main__':
    main()
