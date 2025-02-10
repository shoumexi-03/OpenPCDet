import argparse
import glob
from pathlib import Path
import time
import socket
import csv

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

    def __getitem__(self, index):
        if self.ext == '.bin':
            points = np.fromfile(self.sample_file_list[index], dtype=np.float32).reshape(-1, 4)
        elif self.ext == '.npy':
            points = np.load(self.sample_file_list[index])
        else:
            raise NotImplementedError

        input_dict = {
            'points': points,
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
        writer.writerow(["シーン処理時間[ms]", "サーバ処理時間[ms]", "デシリアライズ時間[ms]", "サーバモデル処理時間[ms]", "同期終了時刻"])

    # データサイズ用
    with open(args.size_file, mode="w", newline="") as file:
        writer = csv.writer(file)
        # 中間データサイズのみ
        writer.writerow(["中間データサイズ[byte]"])

    demo_dataset = DemoDataset(
        dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, training=False,
        root_path=Path(args.data_path), ext=args.ext, logger=logger
    )
    logger.info(f'Total number of samples: \t{len(demo_dataset)}')

    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=demo_dataset)
    model.load_params_from_file(filename=args.ckpt, logger=logger, to_cpu=True)
    model.cuda()
    model.eval()
    
    with torch.no_grad():
        # サーバーのソケットを作成
        server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        #server_socket.bind(("0.0.0.0", 50000))
        # server_socket.bind(("localhost", 50000))
        #すでに利用されているポート番号を指定した場合、50001, 50002...と順にポート番号を利用する
        port = 50000
        while True:
            try:
                # server_socket.bind(("localhost", port))
                server_socket.bind(("0.0.0.0", port))
                break
            except OSError:
                port += 1

        server_socket.listen(1)
        print("サーバーが待機中...")

        # クライアントからの接続を待機
        client_socket, addr = server_socket.accept()
        print(f"クライアントが接続しました: {addr}")

        num_data_bytes = client_socket.recv(4)
        num_data = int.from_bytes(num_data_bytes, byteorder='big')
        print(f"データ数：{num_data}")

        # time_list = []
        # size_list = []
        all_start_time = time.perf_counter()

        for idx in range(num_data):
            logger.info(f'Visualized sample index: \t{idx + 1}')

            # エッジから処理が開始したことを(b"S")を受信し、時刻を取得
            start_notify = client_socket.recv(1)
            if start_notify == b"S":
                server_start_time = time.perf_counter()
            else:
                print("not start")
            print("server_start")

            #pred_dicts, _, data_size = model.forward(client_socket)
            # pred_dicts, _ = model.forward(client_socket)
            pred_dicts, _, server_time_list, data_size = model.forward(client_socket)
            #time_list.append([send_elapsed_time])
            #size_list.append([data_size])

            # サーバ処理終了時刻
            server_end_time = time.perf_counter()

            # 同期終了時刻
            synchrone_end_time = time.time()

            # エッジに処理が終了したことを通知
            client_socket.send(b"E")
            print("server end")

            start_deserialize_time, end_deserialize_time= server_time_list

            # 処理時間
            server_scene_elapsed_time = server_end_time - server_start_time # サーバのシーン処理時間(処理開始通知を受信してから処理終了まで)
            server_run_elapsed_time = server_end_time - start_deserialize_time # サーバの処理時間(中間出力受信終了から処理終了まで)
            deserealize_elapsed_time = end_deserialize_time - start_deserialize_time # デシリアライズ時間(中間出力受信終了からサーバモデル処理開始まで)
            server_model_elapsed_time = server_end_time - end_deserialize_time # サーバモデル処理時間(デシリアライズ終了から処理終了まで)

            # 全部msに変換
            server_scene_elapsed_time = server_scene_elapsed_time * 1000
            server_run_elapsed_time = server_run_elapsed_time * 1000
            deserealize_elapsed_time = deserealize_elapsed_time * 1000
            server_model_elapsed_time = server_model_elapsed_time * 1000

            # 結果をCSVファイルに保存
            # 時間用
            with open(args.time_file, mode="a", newline="") as file:
                writer = csv.writer(file)
                writer.writerow([server_scene_elapsed_time, server_run_elapsed_time, deserealize_elapsed_time, server_model_elapsed_time, synchrone_end_time])
            # データサイズ用
            with open(args.size_file, mode="a", newline="") as file:
                writer = csv.writer(file)
                writer.writerow([data_size])

            # シーン処理時間をmsで表示
            print(f"シーン処理時間：{server_scene_elapsed_time} [ms]")

            # # データを取得(可視化用)
            # data_dict = demo_dataset[idx]
            # data_dict = demo_dataset.collate_batch([data_dict])

            # V.draw_scenes(
            #    points=data_dict['points'][:, 1:], ref_boxes=pred_dicts[0]['pred_boxes'],
            #    ref_scores=pred_dicts[0]['pred_scores'], ref_labels=pred_dicts[0]['pred_labels']
            # )

            #if not OPEN3D_FLAG:
            #    mlab.show(stop=True)

    #ソケットを終了
    client_socket.close()
    server_socket.close()
    
    all_end_time = time.perf_counter()
    elapsed_time = all_end_time - all_start_time

    # csv_file = "/home/nogu/SC_datasize_VoxelRCNN_after_VFE_reduction.csv"

    # with open(csv_file, "w") as file:
    #     writer = csv.writer(file)
    #     writer.writerows(size_list)
    
    print(f"処理時間：{elapsed_time}")
    logger.info('Demo done.')


if __name__ == '__main__':
    main()
