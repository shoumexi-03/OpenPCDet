import argparse
import glob
from pathlib import Path

try:
    import open3d
    from visual_utils import open3d_vis_utils as V
    OPEN3D_FLAG = True
except:
    import mayavi.mlab as mlab
    from visual_utils import visualize_utils as V
    OPEN3D_FLAG = False

import onnx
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
    file_name = args.ckpt.split('/')[-1].split('.')[0]
    onnx_file_path = f'{file_name}.onnx'
    # dummy_input = torch.ones(16000, 32, 4).cuda()
    # torch.onnx.export(model,
    #                           dummy_input,
    #                           onnx_file_path,
    #                           verbose=True,)
    with torch.no_grad():
        for idx, data_dict in enumerate(demo_dataset):
            logger.info(f'Visualized sample index: \t{idx + 1}')
            data_dict = demo_dataset.collate_batch([data_dict])
            load_data_to_gpu(data_dict)
            # print(data_dict)
            # data_dict["frame_id"] = torch.tensor(data_dict["frame_id"])
            # data_dictの各要素のサイズを確認
            # サイズがない場合は表示しない
            for key in data_dict.keys():
                if key in ["frame_id", "batch_size"]:
                    continue
                print(f"{key}: {data_dict[key].shape}")
            # このサイズをもとにdummy_inputを作成
            dummy_input = {}
            for key in data_dict.keys():
                if key in ["frame_id", "batch_size"]:
                    continue
                dummy_input[key] = torch.randn(data_dict[key].shape).cuda()
            dummy_input["batch_size"] = 1
                
                
            # #data_dictからframe_idを削除
            # data_dict.pop("frame_id")
            #onnx export
            # torch.onnx.export(model, data_dict, onnx_file_path, verbose=True)
            # ONNXエクスポート前にdata_dictをタプルに包む
            # data_dict_tuple = (data_dict,{})
            # dummy_input = torch.randn(16000, 32, 4).cuda()
            # torch.onnx.export(model=model, args=({"voxels":data_dict["voxels"], "voxel_num_points":data_dict["voxel_num_points"], "voxel_coords":data_dict["voxel_coords"],"batch_size": 1},{}), f=onnx_file_path, verbose=True)
            # torch.onnx.export(model=model, args=data_dict_tuple, f=onnx_file_path, verbose=True)

            torch.onnx.export(model,
                              (dummy_input, {}),
                              onnx_file_path,
                              verbose=True)
                            #   input_names=['voxels', 'voxel_num_points', 'voxel_coords', 'batch_size'],
                            #   output_names=['pred_dicts', 'recall_dicts'],
                            #   dynamic_axes={'voxels': {0: 'batch_size'}, 'voxel_num_points': {0: 'batch_size'}, 'voxel_coords': {0: 'batch_size'}, 'batch_size': {0: 'batch_size'}, 'pred_dicts': {0: 'batch_size'}, 'recall_dicts': {0: 'batch_size'}})
            print(f"Exported model to {onnx_file_path}")
            # pred_dicts, _ = model.forward(data_dict)

            # V.draw_scenes(
            #     points=data_dict['points'][:, 1:], ref_boxes=pred_dicts[0]['pred_boxes'],
            #     ref_scores=pred_dicts[0]['pred_scores'], ref_labels=pred_dicts[0]['pred_labels']
            # )

            # if not OPEN3D_FLAG:
            #     mlab.show(stop=True)

    logger.info('Demo done.')


if __name__ == '__main__':
    main()
