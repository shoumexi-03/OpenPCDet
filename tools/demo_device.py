import argparse
import glob
from pathlib import Path
import time
import socket
import csv
import re

try:
    import open3d
    from visual_utils import open3d_vis_utils as V
    OPEN3D_FLAG = True
except:
    import mayavi.mlab as mlab
    from visual_utils import visualize_utils as V
    OPEN3D_FLAG = False

import numpy as np
import torch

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

    def __getitem__(self, index_tuple):
        index = index_tuple[0]
        points_index = index_tuple[1]
        non_points_index = "points_2" if points_index == "points_1" else "points_1"
        if self.ext == '.bin':
            points = np.fromfile(self.sample_file_list[index], dtype=np.float32).reshape(-1, 4)
        elif self.ext == '.npy':
            points = np.load(self.sample_file_list[index])
        else:
            raise NotImplementedError

        input_dict = {
            points_index: points,
            non_points_index: np.zeros((1, 4), dtype=np.float32),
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
    # 評価結果を保存するCSVファイルのパス
    parser.add_argument('--result_file', type=str, default='result.csv', help='specify the path of result file')
    # どの点群を処理するか指定(points_1, points_2, ...)
    parser.add_argument('--points', type=str, required=True, help='specify the point cloud data')

    args = parser.parse_args()

    cfg_from_yaml_file(args.cfg_file, cfg)
    return args, cfg


def main():
    args, cfg = parse_config()
    logger = common_utils.create_logger()
    logger.info('-----------------Quick Demo of OpenPCDet-------------------------')

    # 評価結果を保存するCSVファイルを作成
    with open(args.result_file, mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["シーン処理時間[ms]", "エッジ処理時間[ms]", "エッジモデル処理時間[ms]", "シリアライズ時間[ms]", "送信時間[ms]", "同期開始時刻"])

    demo_dataset = DemoDataset(
        dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, training=False,
        root_path=Path(args.data_path), ext=args.ext, logger=logger
    )
    logger.info(f'Total number of samples: \t{len(demo_dataset)}')
    # サンプル数を保持
    num_data = len(demo_dataset)

    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=demo_dataset)
    model.load_params_from_file(filename=args.ckpt, logger=logger, to_cpu=True)
    model.cuda()
    model.eval()

    with torch.no_grad():
        num_data = len(demo_dataset)
        num_data_bytes = num_data.to_bytes(4, byteorder='big')
        # サーバーに接続
        client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        #client_socket.connect(("192.168.5.143", 50001))
        # client_socket.connect(("localhost", 50000))
        number = int(re.search(r'\d+', args.points).group())
        # port = 50000 + 5 * (number - 1)
        port = 50000
        print(f"ポート番号：{port}")
        client_port = 50000 + 5 * (number - 1)
        # print(f"クライアントポート番号：{client_port}")
        # port_max = client_port + 4
        # 5種類のポート番号を順に試す

        # client_portの確保
        while True:
            try:
                client_socket.bind(("localhost", client_port))
                print(f"クライアントポート番号：{client_port}")
                break
            except:
                client_port += 1
                if client_port > 50004:
                    print("ポート番号が不足しています")
                    exit()
                
        # ポート番号の確保
        while True:
            try:
                client_socket.connect(("localhost", port))
                print(f"接続成功：ポート番号{port}")
                break
            except:
                port += 1
        client_socket.send(num_data_bytes)
        
        # time_list = []
        # size_list = []
        # send_time = [] # 転送時間計測用
        # 全体の開始時刻
        all_start_time = time.perf_counter()

        # for idx, data_dict in enumerate(demo_dataset):
        for idx in range(num_data):
            logger.info(f'Visualized sample index: \t{idx + 1}')

            # サーバから処理が開始したことを受信し、時刻を取得
            start_notify = client_socket.recv(1)
            if start_notify == b"S":
                synchrone_start_time = time.time() # 同期開始時刻
                edge_start_time = time.perf_counter() # 各シーンの推論開始時刻

            # print("処理開始")

            # データを取得し、処理を行う
            data_dict = demo_dataset[idx, args.points]
            data_dict = demo_dataset.collate_batch([data_dict])
            load_data_to_gpu(data_dict)
            send_prepare_start_time, send_prepare_end_time, send_end_time, edge_end_time = model.forward(data_dict, client_socket)
            
            # 処理時間
            edge_scene_elapsed_time = edge_end_time - edge_start_time # エッジのシーン処理時間(処理開始通知受信〜処理終了通知受信)
            edge_run_elapsed_time = send_end_time - edge_start_time # エッジの処理時間(処理開始通知受信〜中間出力送信終了)
            edge_model_elapsed_time = send_prepare_start_time - edge_start_time # エッジモデル処理時間(処理開始通知受信〜シリアライズ開始)
            serialize_elapsed_time = send_prepare_end_time - send_prepare_start_time # シリアライズ時間(エッジモデル処理終了〜中間出力送信開始)
            send_elapsed_time = send_end_time - send_prepare_end_time # 送信時間(シリアライズ終了〜中間出力送信終了)

            # 全部msに変換
            edge_scene_elapsed_time = edge_scene_elapsed_time * 1000
            edge_run_elapsed_time = edge_run_elapsed_time * 1000
            edge_model_elapsed_time = edge_model_elapsed_time * 1000
            serialize_elapsed_time = serialize_elapsed_time * 1000
            send_elapsed_time = send_elapsed_time * 1000

            # 結果をCSVファイルに保存
            with open(args.result_file, mode="a", newline="") as file:
                writer = csv.writer(file)
                writer.writerow([
                    edge_scene_elapsed_time, edge_run_elapsed_time, edge_model_elapsed_time, serialize_elapsed_time, send_elapsed_time, synchrone_start_time
                ])

            # print(f"シーン処理時間：{scene_elapsed_time}")
            # シーン処理時間をmsで表示
            print(f"シーン処理時間：{edge_scene_elapsed_time} [ms]")

            # 0.1秒待機(サーバの準備時間を考慮)
            # time.sleep(1)
    
    #ソケットを終了
    # client_socket.close()
    
    all_end_time = time.perf_counter()
    elapsed_time = all_end_time - all_start_time
    
    print(f"処理時間：{elapsed_time}")
    logger.info('Demo done.')


if __name__ == '__main__':
    main()
