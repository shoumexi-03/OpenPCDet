import os
import torch
from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import build_dataloader
from pcdet.models import build_network, load_data_to_gpu

cfg_file = 'cfgs/custom_models/master_thesis/voxel_rcnn_car.yaml'
cfg_from_yaml_file(cfg_file, cfg)
cfg.MODEL.POST_PROCESSING.SCORE_THRESH = 0.0

test_set, test_loader, sampler = build_dataloader(
    dataset_cfg=cfg.DATA_CONFIG,
    class_names=cfg.CLASS_NAMES,
    batch_size=1,
    dist=False, workers=1, logger=None, training=False
)

model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=test_set)
model.cuda()
model.eval()

ckpt_path = '../output/custom_models/master_thesis/voxel_rcnn_car/default/train/20260605124137/ckpt/checkpoint_epoch_46.pth'
ckpt = torch.load(ckpt_path, map_location='cuda')
model.load_state_dict(ckpt['model_state'])

batch_dict = next(iter(test_loader))
load_data_to_gpu(batch_dict)

with torch.no_grad():
    for cur_module in model.module_list:
        batch_dict = cur_module(batch_dict)
        print(f"After {cur_module.__class__.__name__}:")
        for key in batch_dict:
            val = batch_dict[key]
            if isinstance(val, torch.Tensor) and val.dtype in [torch.float32, torch.float64, torch.float16]:
                has_nan = torch.isnan(val).any().item()
                has_inf = torch.isinf(val).any().item()
                if has_nan or has_inf:
                    print(f"  --> {key} contains NaN: {has_nan}, Inf: {has_inf}")

