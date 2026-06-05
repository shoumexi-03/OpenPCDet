import torch
from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import build_dataloader
from pcdet.models import build_network, load_data_to_gpu

cfg_file = 'cfgs/custom_models/master_thesis/voxel_rcnn_car.yaml'
cfg_from_yaml_file(cfg_file, cfg)

test_set, test_loader, sampler = build_dataloader(
    dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, batch_size=1, dist=False, workers=1, logger=None, training=True
)

model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=test_set)
model.cuda()
model.train() # TRAIN MODE

ckpt_path = '../output/custom_models/master_thesis/voxel_rcnn_car/default/train/20260605124137/ckpt/checkpoint_epoch_46.pth'
ckpt = torch.load(ckpt_path, map_location='cuda')
model.load_state_dict(ckpt['model_state'])

batch_dict = next(iter(test_loader))
load_data_to_gpu(batch_dict)

with torch.no_grad():
    for cur_module in model.module_list:
        batch_dict = cur_module(batch_dict)
        if cur_module.__class__.__name__ == 'AnchorHeadSingle':
            box_preds = cur_module.forward_ret_dict['box_preds']
            print(f"box_preds min: {box_preds.min().item()}, max: {box_preds.max().item()}")
            spatial = batch_dict['spatial_features_2d']
            print(f"spatial_features_2d min: {spatial.min().item()}, max: {spatial.max().item()}")

