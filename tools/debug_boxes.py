import os
import torch
from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import build_dataloader
from pcdet.models import build_network, load_data_to_gpu

# 1. Load config
cfg_file = 'cfgs/custom_models/master_thesis/voxel_rcnn_car.yaml'
cfg_from_yaml_file(cfg_file, cfg)
cfg.MODEL.POST_PROCESSING.SCORE_THRESH = 0.0

# 2. Build dataloader
test_set, test_loader, sampler = build_dataloader(
    dataset_cfg=cfg.DATA_CONFIG,
    class_names=cfg.CLASS_NAMES,
    batch_size=1,
    dist=False, workers=1, logger=None, training=False
)

# 3. Build network
model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=test_set)
model.cuda()
model.eval()

# 4. Load checkpoint
ckpt_path = '../output/custom_models/master_thesis/voxel_rcnn_car/default/train/20260605124137/ckpt/checkpoint_epoch_46.pth'
ckpt = torch.load(ckpt_path, map_location='cuda')
model.load_state_dict(ckpt['model_state'])

# 5. Get a batch and predict
batch_dict = next(iter(test_loader))
load_data_to_gpu(batch_dict)

with torch.no_grad():
    pred_dicts, ret_dict = model(batch_dict)

print("==== GT BOXES ====")
gt_boxes = batch_dict['gt_boxes'][0].cpu().numpy()
print(gt_boxes)

print("\n==== PRED BOXES (Top 5) ====")
pred_boxes = pred_dicts[0]['pred_boxes'].cpu().numpy()
pred_scores = pred_dicts[0]['pred_scores'].cpu().numpy()
pred_labels = pred_dicts[0]['pred_labels'].cpu().numpy()
for i in range(min(5, len(pred_boxes))):
    print(f"Score: {pred_scores[i]:.4f}, Label: {pred_labels[i]}, Box: {pred_boxes[i]}")

print("\n==== PRED BOXES (Random 5) ====")
import numpy as np
indices = np.random.choice(len(pred_boxes), min(5, len(pred_boxes)), replace=False)
for i in indices:
    print(f"Score: {pred_scores[i]:.4f}, Label: {pred_labels[i]}, Box: {pred_boxes[i]}")
