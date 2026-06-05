import torch
import numpy as np
from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import build_dataloader

cfg_file = 'cfgs/custom_models/master_thesis/voxel_rcnn_car.yaml'
cfg_from_yaml_file(cfg_file, cfg)

train_set, train_loader, sampler = build_dataloader(
    dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, batch_size=1, dist=False, workers=1, logger=None, training=True
)

for i in range(100):
    data_dict = train_set[i]
    p = data_dict['points_1']
    if len(p) > 0:
        if np.abs(p[:, :3]).max() > 100:
            print(f"Frame {i} has outliers! Max val: {np.abs(p[:, :3]).max()}")

