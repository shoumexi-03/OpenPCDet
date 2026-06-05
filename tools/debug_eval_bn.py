import torch
from pcdet.config import cfg, cfg_from_yaml_file
from pcdet.datasets import build_dataloader
from pcdet.models import build_network, load_data_to_gpu
from pcdet.utils import common_utils

cfg_file = 'cfgs/custom_models/master_thesis/voxel_rcnn_car.yaml'
cfg_from_yaml_file(cfg_file, cfg)

test_set, test_loader, sampler = build_dataloader(
    dataset_cfg=cfg.DATA_CONFIG, class_names=cfg.CLASS_NAMES, batch_size=4, dist=False, workers=4, logger=common_utils.create_logger(), training=False
)

model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=test_set)
model.cuda()

ckpt_path = '../output/custom_models/master_thesis/voxel_rcnn_car/default/train/20260605124137/ckpt/checkpoint_epoch_46.pth'
ckpt = torch.load(ckpt_path, map_location='cuda')
model.load_state_dict(ckpt['model_state'])

model.eval()
# Force all Batch Norm layers into train mode
for m in model.modules():
    if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
        m.train()

from pcdet.models import model_nms_utils
det_annos = []
with torch.no_grad():
    for i, batch_dict in enumerate(test_loader):
        load_data_to_gpu(batch_dict)
        pred_dicts, ret_dict = model(batch_dict)
        
        for index in range(batch_dict['batch_size']):
            if 'pred_boxes' in pred_dicts[index]:
                print(f"Batch {i}, sample {index}: predicted {len(pred_dicts[index]['pred_boxes'])} boxes")
            else:
                print(f"Batch {i}, sample {index}: 0 boxes")
        
        annos = test_set.generate_prediction_dicts(
            batch_dict, pred_dicts, class_names=cfg.CLASS_NAMES,
            output_path=None
        )
        det_annos += annos
        if i >= 2: break

result_str, result_dict = test_set.evaluation(
    det_annos, cfg.CLASS_NAMES,
    eval_metric=cfg.MODEL.POST_PROCESSING.EVAL_METRIC,
    output_path=None
)
print(result_str)
