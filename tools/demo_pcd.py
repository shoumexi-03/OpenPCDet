import argparse
import glob
from pathlib import Path

try:
    import open3d as o3d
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
    def __init__(self, dataset_cfg, class_names, training=True, root_path=None, logger=None, ext='.pcd'):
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
        elif self.ext == '.pcd':
            points = self.parse_pcd(self.sample_file_list[index])
            print(points)
        else:
            raise NotImplementedError

        input_dict = {
            'points': points,
            'frame_id': index,
        }

        data_dict = self.prepare_data(data_dict=input_dict)
        return data_dict
    
    def parse_pcd(self, pcd_file):
        points = []
        with open(pcd_file, 'r') as f:
            lines = f.readlines()
        data_section = False
        for line in lines:
            if line.startswith('DATA'):
                data_section = True
                continue
            if data_section:
                # 分割してx, y, z, intensityを取得
                values = line.split()
                x, y, z, intensity = float(values[0]), float(values[1]), float(values[2]), float(values[3])
                points.append([x, y, z, intensity])
        return np.array(points)



def parse_config():
    parser = argparse.ArgumentParser(description='arg parser')
    parser.add_argument('--cfg_file', type=str, default='cfgs/kitti_models/second.yaml',
                        help='specify the config for demo')
    parser.add_argument('--data_path', type=str, default='demo_data',
                        help='specify the point cloud data file or directory')
    parser.add_argument('--ckpt', type=str, default=None, help='specify the pretrained model')
    parser.add_argument('--ext', type=str, default='.pcd', help='specify the extension of your point cloud data file')

    args = parser.parse_args()

    cfg_from_yaml_file(args.cfg_file, cfg)

    return args, cfg

def visualize_point_cloud(points, ref_boxes=None, ref_scores=None, ref_labels=None, point_size=1.0):
    # Torch tensor を NumPy 配列に変換
    if isinstance(points, torch.Tensor):
        points = points.cpu().numpy()

    # refも同様に変換
    if ref_boxes is not None and isinstance(ref_boxes, torch.Tensor):
        ref_boxes = ref_boxes.cpu().numpy()
    if ref_scores is not None and isinstance(ref_scores, torch.Tensor):
        ref_scores = ref_scores.cpu().numpy()
    if ref_labels is not None and isinstance(ref_labels, torch.Tensor):
        ref_labels = ref_labels.cpu().numpy()

    # 最初の3つの要素を取り出す
    points = points[:, :3]

    # Create Open3D point cloud object
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    
    # Create a visualizer
    vis = o3d.visualization.Visualizer()
    vis.create_window()

    # Set point color to white
    colors = np.ones_like(points)  # Create an array of ones with the same shape as points
    pcd.colors = o3d.utility.Vector3dVector(colors)
    
    # Add point cloud to the visualizer
    vis.add_geometry(pcd)
    
    # Set point size
    render_option = vis.get_render_option()
    render_option.point_size = point_size
    render_option.background_color = np.array([0, 0, 0])  # 背景色を黒に設定

    # Define colors based on ref_labels
    label_to_color = {
        0: [1, 0, 0],  # Red
        1: [0, 1, 0],  # Green
        2: [0, 0, 1],  # Blue
        # Add more colors as needed
    }
    
    # Add boxes if provided
    if ref_boxes is not None and ref_labels is not None:
        for box, label in zip(ref_boxes, ref_labels):
            # Extract the box parameters
            center = box[:3]
            size = box[3:6]
            rotation = box[6]

            # Create an oriented bounding box
            obb = o3d.geometry.OrientedBoundingBox(center, np.eye(3), size)
            obb.rotate(o3d.geometry.get_rotation_matrix_from_xyz((0, 0, rotation)))
            obb.color = label_to_color.get(label, [1, 1, 1])  # Default color is white if label not found
            
            vis.add_geometry(obb)
    
    # Add boxes, scores, labels as needed here
    
    # Run the visualizer
    vis.run()
    vis.destroy_window()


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
    with torch.no_grad():
        for idx, data_dict in enumerate(demo_dataset):
            logger.info(f'Visualized sample index: \t{idx + 1}')
            data_dict = demo_dataset.collate_batch([data_dict])
            load_data_to_gpu(data_dict)
            pred_dicts, _ = model.forward(data_dict)

            # V.draw_scenes(
            #     points=data_dict['points'][:, 1:], ref_boxes=pred_dicts[0]['pred_boxes'],
            #     ref_scores=pred_dicts[0]['pred_scores'], ref_labels=pred_dicts[0]['pred_labels']
            # )
            visualize_point_cloud(data_dict['points'][:, 1:], ref_boxes=pred_dicts[0]['pred_boxes'],
                                  ref_scores=pred_dicts[0]['pred_scores'], ref_labels=pred_dicts[0]['pred_labels'],
                                  point_size=3.0)

            if not OPEN3D_FLAG:
                mlab.show(stop=True)

    logger.info('Demo done.')


if __name__ == '__main__':
    main()
