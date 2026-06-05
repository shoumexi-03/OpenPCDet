import torch
from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import build_dataloader
from pcdet.models import build_network, load_data_to_gpu

cfg_file = 'cfgs/custom_models/master_thesis/voxel_rcnn_car.yaml'
cfg_from_yaml_file(cfg_file, cfg)

train_set, train_loader, sampler = build_dataloader(
    dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, batch_size=1, dist=False, workers=1, logger=None, training=True
)

model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=train_set)
model.cuda()
model.train() # <--- TRAIN MODE

ckpt_path = '../output/custom_models/master_thesis/voxel_rcnn_car/default/train/20260605124137/ckpt/checkpoint_epoch_46.pth'
ckpt = torch.load(ckpt_path, map_location='cuda')
model.load_state_dict(ckpt['model_state'])

batch_dict = next(iter(train_loader))
load_data_to_gpu(batch_dict)

with torch.no_grad(): # Use no_grad to prevent memory leak
    for cur_module in model.module_list:
        batch_dict = cur_module(batch_dict)
        for key in batch_dict:
            val = batch_dict[key]
            if isinstance(val, torch.Tensor) and val.dtype in [torch.float32, torch.float64, torch.float16]:
                has_nan = torch.isnan(val).any().item()
                has_inf = torch.isinf(val).any().item()
                if has_nan or has_inf:
                    print(f"[{cur_module.__class__.__name__}] {key} contains NaN: {has_nan}, Inf: {has_inf}")

