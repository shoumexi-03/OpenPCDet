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
    # 評価結果を保存するCSVファイルのパス
    parser.add_argument('--result_file', type=str, default='result.csv', help='specify the path of result file')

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
        port = 50000
        # 50004までのポート番号を順に試す
        while True:
            try:
                client_socket.connect(("localhost", port))
                break
            except:
                port += 1
                if port > 50004:
                    print("ポート番号が不足しています")
                    exit()
        client_socket.send(num_data_bytes)
        
        # time_list = []
        # size_list = []
        # send_time = [] # 転送時間計測用
        # 全体の開始時刻
        all_start_time = time.perf_counter()

        # for idx, data_dict in enumerate(demo_dataset):
        for idx in range(num_data):
            logger.info(f'Visualized sample index: \t{idx + 1}')

            # サーバに処理を開始したことを通知
            client_socket.send(b"S")

            # 同期開始時刻
            synchrone_start_time = time.time()

            edge_start_time = time.perf_counter() # 各シーンの推論開始時刻

            # データを取得
            data_dict = demo_dataset[idx]
            # print(edge_start_time)
            data_dict = demo_dataset.collate_batch([data_dict])
            load_data_to_gpu(data_dict)
            #preprocess_end_time = time.perf_counter()
            #pred_dicts, _, edge_elapsed_time = model.forward(data_dict, scene_start_time, client_socket)
            #pred_dicts, _ = model.forward(data_dict, scene_start_time, client_socket)
            # pred_dicts, _ = model.forward(data_dict, client_socket)
            send_prepare_start_time, send_prepare_end_time, send_end_time, edge_end_time = model.forward(data_dict, client_socket)
            #pred_dicts, _, edge_start_time = model.forward(data_dict, client_socket) # シリアライズ手法比較用
            # data_size = model.forward(data_dict, client_socket)
            # pred_dicts, _, data_size = model.forward(data_dict, client_socket)
            # pred_dicts, _, edge_end_time = model.forward(data_dict, client_socket)
            # send_elapsed_time = model.forward(data_dict, client_socket) # 転送時間計測用
            # send_time.append(send_elapsed_time) # 転送時間計測用
            #time_row = model.forward(data_dict, scene_start_time, client_socket)
            #time_list.append(time_row)
            
            # 処理時間
            edge_scene_elapsed_time = edge_end_time - edge_start_time # エッジのシーン処理時間(処理開始から処理終了通知を送信するまで)
            edge_run_elapsed_time = send_end_time - edge_start_time # エッジの処理時間(処理開始から中間出力送信終了まで)
            edge_model_elapsed_time = send_prepare_start_time - edge_start_time # エッジモデル処理時間(処理開始からシリアライズ開始まで)
            serialize_elapsed_time = send_prepare_end_time - send_prepare_start_time # シリアライズ時間(エッジモデル処理終了から中間出力送信開始まで)
            send_elapsed_time = send_end_time - send_prepare_end_time # 送信時間(シリアライズ終了から中間出力送信終了まで)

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
            time.sleep(0.1)

            # リストにデータサイズを追加
            # size_list.append(data_size)

            # time_list.append([scene_elapsed_time, edge_elapsed_time])


            #time_list.append(time_row)
            #edge_total_time += edge_elapsed_time
            #send_total_time += send_elapsed_time

            # V.draw_scenes(
            #    points=data_dict['points'][:, 1:], ref_boxes=pred_dicts[0]['pred_boxes'],
            #    ref_scores=pred_dicts[0]['pred_scores'], ref_labels=pred_dicts[0]['pred_labels']
            # )

            # if not OPEN3D_FLAG:
            #    mlab.show(stop=True)
    
    #ソケットを終了
    client_socket.close()
    
    all_end_time = time.perf_counter()
    elapsed_time = all_end_time - all_start_time

    # time_csv_file = "/home/nogu/time_conv1.csv"
    # data_csv_file = "/home/nogu/data_size_conv1_20240206.csv"
    # # send_time_csv_file = "/home/nogu/send_time_conv1.csv"
    
    # with open(data_csv_file, mode="w", newline="") as file:
    #     writer = csv.writer(file)
    #     #writer.writerow(["prepare", "send", "pred_send", "pred_prepare", "recall_send", "recall_prepare"])
    #     writer.writerow(["変換なし","","","COO変換"])
    #     writer.writerow(["pickle", "JSON", "MessagePack", "pickle", "JSON", "MessagePack"])
    #     for row in size_list:
    #         writer.writerow(row)

    # with open(time_csv_file, mode="w", newline="") as file:
    #     writer = csv.writer(file)
    #     writer.writerow(["scene", "edge"])
    #     for row in time_list:
    #         writer.writerow(row)

    # with open(send_time_csv_file, mode="w", newline="") as file:
    #     writer = csv.writer(file)
    #     writer.writerow(["send"])
    #     for row in send_time:
    #         writer.writerow(row)
    
    print(f"処理時間：{elapsed_time}")
    #print(f"エッジ処理時間：{edge_elapsed_time}")
    #print(f"データ転送時間：{send_elapsed_time}")
    logger.info('Demo done.')


if __name__ == '__main__':
    main()
