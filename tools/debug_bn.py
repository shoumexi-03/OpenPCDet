import torch
from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import build_dataloader
from pcdet.models import build_network

cfg_file = 'cfgs/custom_models/master_thesis/voxel_rcnn_car.yaml'
cfg_from_yaml_file(cfg_file, cfg)
test_set, test_loader, sampler = build_dataloader(
    dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, batch_size=1, dist=False, workers=1, logger=None, training=False
)
model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=test_set)
ckpt_path = '../output/custom_models/master_thesis/voxel_rcnn_car/default/train/20260605124137/ckpt/checkpoint_epoch_46.pth'
ckpt = torch.load(ckpt_path, map_location='cpu')

for key, val in ckpt['model_state'].items():
    if 'running_var' in key or 'running_mean' in key:
        if torch.isnan(val).any() or torch.isinf(val).any():
            print(f"CORRUPTED STATS: {key}")
        if val.max() > 1e4:
            print(f"LARGE STATS: {key} max={val.max()}")

