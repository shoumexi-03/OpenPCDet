import argparse
import glob
from pathlib import Path
import datetime
import csv
import os
import time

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
        start = time.time()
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
        end = time.time()
        print(f"data:{end - start}")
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

    # data_list = []
    # if os.path.isdir(args.data_path):
    #     for file_name in os.listdir(args.data_path):
    #         data_list.append(args.data_path + '/' + file_name)
    #     data_list.sort()
    # else:
    #     data_list.append(args.data_path)

    # demo_dataset = DemoDataset(
    #     dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, training=False,
    #     root_path=Path("demo_data"), ext=args.ext, logger=logger
    # )
    # logger.info(f'Total number of samples: \t{len(data_list)}')
    #dataset_start_time = time.perf_counter()
    demo_dataset = DemoDataset(
        dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, training=False,
        root_path=Path(args.data_path), ext=args.ext, logger=logger
    )
    #dataset_end_time = time.perf_counter()
    #print(dataset_end_time - dataset_start_time)
    #exit(1)
    logger.info(f'Total number of samples: \t{len(demo_dataset)}')

    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=demo_dataset)
    model.load_params_from_file(filename=args.ckpt, logger=logger, to_cpu=True)
    model.cuda()
    model.eval()
    #module = [datetime.timedelta()] * 9
    time_list = []
    module_sum_raitos = [0,0,0,0,0,0]
    start_time = time.perf_counter()
    with torch.no_grad():
        scene_start_time = time.perf_counter()
        for idx, data_dict in enumerate(demo_dataset):
        #for idx, data_path in enumerate(data_list):
            #bbb = time.time()
            #print(bbb - aaa)
            logger.info(f'Visualized sample index: \t{idx + 1}')
            #scene_start_time = datetime.datetime.now() # 各シーンの推論開始時刻
            #scene_start_time = time.perf_counter()
            # demo_dataset = DemoDataset(
            #     dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, training=False,
            #     root_path=Path(data_path), ext=args.ext, logger=logger
            # )
            # data_dict = demo_dataset.collate_batch([demo_dataset[0]])
            data_dict = demo_dataset.collate_batch([data_dict])
            load_data_to_gpu(data_dict)
            #preprocess_end_time = time.perf_counter()
            #preprocess_elapsed_time = preprocess_end_time - scene_start_time
            pred_dicts, _, module_times = model.forward(data_dict)
            #module_times[0] = preprocess_elapsed_time
            #print(module_times)
            module_sum_time = sum(module_times)
            #print(module_sum_time)
            module_raitos = [time / module_sum_time * 100 for time in module_times]
            print(module_raitos)
            module_sum_raitos = [x + y for x,y in zip(module_sum_raitos, module_raitos)]
            print(module_sum_raitos)
            # for i in range(0, 9):
            #     module[i] += module_times[i]

            #scene_end_time = datetime.datetime.now() # 各シーンの推論終了時刻
            #scene_end_time = time.perf_counter()
            #scene_elapsed_time = scene_end_time - scene_start_time # 各シーンの推論時間
            #preprocess_elapsed_time = preprocess_end_time - scene_start_time # 前処理時間
            #module_elapsed_time = scene_end_time - preprocess_end_time # モジュール実行時間
            # time_row = [scene_elapsed_time, preprocess_elapsed_time, module_elapsed_time]
            # time_row.extend(module_times)
            # time_list.append(time_row)
            #time_list.append([scene_elapsed_time, preprocess_elapsed_time, module_elapsed_time])
            # time_list.append([scene_elapsed_time])
            # print(scene_elapsed_time)
            # print(preprocess_elapsed_time)
            # print(module_elapsed_time)

            #scene_start_time = time.perf_counter()
            

            # V.draw_scenes(
            #     points=data_dict['points'][:, 1:], ref_boxes=pred_dicts[0]['pred_boxes'],
            #     ref_scores=pred_dicts[0]['pred_scores'], ref_labels=pred_dicts[0]['pred_labels']
            # )
            # if not OPEN3D_FLAG:
            #     mlab.show(stop=True)

    # for i in range(0, 8):
    #     module_raito = module[i] / module[8] * 100
    #     print(f"{i}:{module[i]}({module_raito}%)")
    # print(f"sum:{module[8]}")    

    end_time = time.perf_counter()
    elapsed_time = end_time - start_time

    module_ave_raitos = [raito / len(demo_dataset) for raito in module_sum_raitos]
    print(f"モジュール平均：{module_ave_raitos}")

    """
    csv_file = "/home/nogu/edge_only_20231018.csv"
    
    with open(csv_file, mode="w", newline="") as file:
        writer = csv.writer(file)
        #writer.writerow(["scene", "preprocess", "module", "1", "2", "3", "4", "5", "6", "7", "8", "9"])
        writer.writerow(["scene", "preprocess", "module"])
        for row in time_list:
            writer.writerow(row)
    """

    print(f"処理時間：{elapsed_time}")

    logger.info('Demo done.')


if __name__ == '__main__':
    main()
