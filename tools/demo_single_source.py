import argparse
import glob
from pathlib import Path
import numpy as np
import torch
from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import DatasetTemplate
from pcdet.models import build_network, load_data_to_gpu
from pcdet.utils import common_utils
from visual_utils import open3d_vis_utils as V

class DemoDatasetSingle(DatasetTemplate):
    """Dataset that supports running with points_1 only, points_2 only, or both.

    If only one source is present, the other is filled by copying the available points
    so downstream code (which expects both) can run without modification.
    """

    def __init__(self, dataset_cfg, class_names, training=True, root_path=None, logger=None, ext='.bin', source='both'):
        super().__init__(dataset_cfg=dataset_cfg, class_names=class_names, training=training, root_path=root_path, logger=logger)
        self.root_path = root_path
        self.ext = ext
        self.source = source  # 'points_1', 'points_2' or 'both'

        if self.root_path.is_dir():
            data_file_list = glob.glob(str(root_path / f'*{self.ext}'))
        else:
            data_file_list = [self.root_path]
        data_file_list.sort()
        self.sample_file_list = data_file_list

    def __len__(self):
        return len(self.sample_file_list)

    def _counterpart_path(self, p: Path, from_tag: str, to_tag: str):
        # replace occurrence of from_tag with to_tag in filename (string-level)
        return Path(str(p).replace(from_tag, to_tag))

    def __getitem__(self, index):
        p = Path(self.sample_file_list[index])
        if self.ext == '.bin':
            if self.source == 'points_1':
                points_1 = np.fromfile(p, dtype=np.float32).reshape(-1, 4)
                p2 = self._counterpart_path(p, '-1', '-2')
                points_2 = np.array([[0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
            elif self.source == 'points_2':
                points_2 = np.fromfile(p, dtype=np.float32).reshape(-1, 4)
                # print(f"points_2 shape before transform: {points_2.shape}")

                # # points_2の0が含まれない要素を５つ表示
                # non_zero_elements = points_2[points_2[:, 0] != 0]
                # for i in range(min(5, non_zero_elements.shape[0])):
                #     print(f'points_2[{i}] = {non_zero_elements[i]}')

                transform_matrix = np.array([
                    [-7.76033938e-01,  6.30395445e-01,  1.62980686e-02,  3.70604252e+01],
                    [-6.28552900e-01, -7.75314141e-01,  6.10074928e-02,  7.68650390e+00],
                    [ 5.11275041e-02,  3.71212911e-02,  9.97927931e-01, -6.12326037e-01],
                    [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]
                ])

                try:
                    # points_2 を box3d_lidar の座標系に変換
                    # print(f"points_2 shape: {points_2.shape}")
                    points_2_batch_id = points_2[:, 3]
                    if points_2.shape[1] > 4:
                        points_2_features = points_2[:, 4:].astype(np.float32) # Extract features
                    else:
                        points_2_features = None
                    points_2_coord = points_2[:, 0:3].astype(np.float32)  # Extract XYZ coordinates
                    # points_2_hom = np.hstack((points_2[:, 1:4], np.ones((points_2.shape[0], 1))))  # Convert to homogeneous coordinates
                    points_2_hom = np.hstack((points_2_coord, np.ones((points_2.shape[0], 1))))  # Convert to homogeneous coordinates
                    # points_2_transformed = (transform_matrix @ points_2_hom.T).T[:, :3].astype(np.float32)  # Apply transformation
                    points_2_transformed = np.dot(transform_matrix, points_2_hom.T).T[:, :3].astype(np.float32)
                    # points_2_transformed = points_2_transformed[:, [2, 1, 0]]  # Convert back to original axis order
                    # points_2_transformed = np.hstack((points_2_batch_id[:, None], points_2_transformed))
                    points_2_transformed = np.hstack((points_2_transformed, points_2_batch_id[:, None]))  # Add batch IDs back
                    if points_2_features is not None:
                        points_2_transformed = np.hstack((points_2_transformed, points_2_features))  # Concatenate features
                    points_2 = points_2_transformed
                except Exception:
                    # 変換に失敗しても無視して読み込みを続行
                    print(f"Failed to transform points_2: {points_2.shape}")
                    pass

                # print(f"points_2 shape after transform: {points_2.shape}")
                # print(f"points_2 sample values (non-zero): ", points_2[points_2[:,1]!=0][:5])

                p1 = self._counterpart_path(p, '-2', '-1')
                points_1 = np.array([[0.0, 0.0, 0.0, 0.0]], dtype=np.float32)

                # V.draw_scenes(points_1=points_2[:, 0:3], points_2=points_1[:, 0:3])
            else:  # both
                points_1 = np.fromfile(p, dtype=np.float32).reshape(-1, 4)
                p2 = self._counterpart_path(p, '-1', '-2')
                if p2.exists():
                    points_2 = np.fromfile(p2, dtype=np.float32).reshape(-1, 4)
                else:
                    points_2 = np.array([[0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        elif self.ext == '.npy':
            arr = np.load(self.sample_file_list[index])
            # npy を単一ソースとして使う場合も、欠損側はダミー1点で代替する
            points_1 = arr
            points_2 = arr.copy() if arr is not None else np.array([[0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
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
    parser = argparse.ArgumentParser(description='Demo single-source for OpenPCDet')
    parser.add_argument('--cfg_file', type=str, default='cfgs/kitti_models/second.yaml', help='config file')
    parser.add_argument('--data_path', type=str, default='demo_data', help='point cloud file or directory')
    parser.add_argument('--ckpt', type=str, default=None, help='pretrained model')
    parser.add_argument('--ext', type=str, default='.bin', help='point cloud file extension')
    parser.add_argument('--source', type=str, default='both', choices=['points_1', 'points_2', 'both'], help='which source to use')
    args = parser.parse_args()
    cfg_from_yaml_file(args.cfg_file, cfg)
    return args, cfg


def main():
    args, cfg = parse_config()
    logger = common_utils.create_logger()
    logger.info('Demo single-source start')

    demo_dataset = DemoDatasetSingle(
        dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, training=False,
        root_path=Path(args.data_path), ext=args.ext, logger=logger, source=args.source
    )
    logger.info(f'Total number of samples: {len(demo_dataset)}')

    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=demo_dataset)
    model.load_params_from_file(filename=args.ckpt, logger=logger, to_cpu=True)
    model.cuda()
    model.eval()

    with torch.no_grad():
        for idx, data_dict in enumerate(demo_dataset):
            logger.info(f'Processing sample index: {idx}')
            data_dict = demo_dataset.collate_batch([data_dict])
            load_data_to_gpu(data_dict)
            pred_dicts, _ = model.forward(data_dict)

            pred_boxes = pred_dicts[0]['pred_boxes'].cpu().numpy()
            pred_scores = pred_dicts[0]['pred_scores'].cpu().numpy()
            pred_labels = pred_dicts[0]['pred_labels'].cpu().numpy()

            # simple sanity checks and filtering
            valid_mask = np.isfinite(pred_scores) & np.all(np.isfinite(pred_boxes), axis=1)
            pred_boxes = pred_boxes[valid_mask]
            pred_scores = pred_scores[valid_mask]
            pred_labels = pred_labels[valid_mask]

            score_thresh = 0.1
            sel = pred_scores > score_thresh
            selected_boxes = pred_boxes[sel]
            selected_scores = pred_scores[sel]
            selected_labels = pred_labels[sel].astype(int)

            logger.info(f'Selected {selected_boxes.shape[0]} boxes (score>{score_thresh})')

            # print a few detections
            for i in range(min(5, selected_boxes.shape[0])):
                logger.info(f'box[{i}] score={selected_scores[i]:.3f} label={selected_labels[i]} box={selected_boxes[i]}')

    logger.info('Demo single-source done')


if __name__ == '__main__':
    main()
