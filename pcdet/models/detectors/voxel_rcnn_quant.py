
from .detector3d_template import Detector3DTemplate
import time
import numpy as np
import torch
import pickle


# モジュールを順番に実行したときに必要となる要素
key_list = [["voxels", "voxel_num_points", "voxel_coords", "batch_size"],
            ["voxel_features", "voxel_coords", "batch_size"],
            ["encoded_spconv_tensor", "encoded_spconv_tensor_stride", "batch_size", "multi_scale_3d_features", "multi_scale_3d_stride"],
            ["spatial_features", "batch_size", "multi_scale_3d_features", "multi_scale_3d_stride"],
            ["spatial_features_2d", "batch_size", "multi_scale_3d_features", "multi_scale_3d_stride"],
            ["batch_size", "batch_box_preds", "batch_cls_preds", "multi_scale_3d_features", "multi_scale_3d_stride"],
            ]

# post_processingで必要となる要素
key_list_post = ["batch_size", "batch_cls_preds", "batch_box_preds", "cls_preds_normalized"]


#辞書型のデータの数値を量子化する関数
def quantize_dict(dict):
    for key in dict:
        if key == "batch_size":
            continue
        dict[key] = dict[key].to(torch.float32)
        dict[key] = (dict[key] * 1000).round().to(torch.int16)
    return dict

def quantize_features(dict):
    if "voxel_features" in dict:
        dict["voxel_features"] = dict["voxel_features"].to(torch.float32)
        dict["voxel_features"] = (dict["voxel_features"] * 1000).round().to(torch.int16)
    return dict

def quantize_coords(dict):
    if "voxel_coords" in dict:
        #dict["voxel_coords"] = dict["voxel_coords"].to(torch.float32)
        dict["voxel_coords"] = dict["voxel_coords"].round().to(torch.int16)
    return dict

#量子化したデータを元に戻す関数
def dequantize_dict(dict):
    if "voxel_features" in dict:
        dict["voxel_features"] = dict["voxel_features"].to(torch.float32)
        dict["voxel_features"] = dict["voxel_features"] / 1000
    return dict


class VoxelRCNN_QUANT(Detector3DTemplate):
    def __init__(self, model_cfg, num_class, dataset):
        super().__init__(model_cfg=model_cfg, num_class=num_class, dataset=dataset)
        self.module_list = self.build_networks()

    def forward(self, batch_dict):
        # for cur_module in self.module_list:
        #     batch_dict = cur_module(batch_dict)

        for i, cur_module in enumerate(self.module_list):
            if i > 0:
                break
            batch_dict = cur_module(batch_dict)

        new_batch_dict = {}
        if i < 5:
            for key in key_list[i]:
                new_batch_dict[key] = batch_dict[key]
        else:
            for key in key_list_post:
                new_batch_dict[key] = batch_dict[key]

        print(new_batch_dict)

        pk_data = pickle.dumps(new_batch_dict)
        print(pk_data.__sizeof__())

        new_batch_dict = quantize_features(new_batch_dict)
        batch_dict = quantize_coords(new_batch_dict)
        #batch_dict = quantize_dict(new_batch_dict)
        #batch_dict = new_batch_dict
        print(batch_dict)

        pk_data = pickle.dumps(batch_dict)
        print(pk_data.__sizeof__())

        batch_dict = dequantize_dict(batch_dict)
        print(batch_dict)

        pk_data = pickle.dumps(batch_dict)
        print(pk_data.__sizeof__())

        for i, cur_module in enumerate(self.module_list):
            if i < 1:
                continue
            print(i)
            batch_dict = cur_module(batch_dict)

        #exit(1)

        if self.training:
            loss, tb_dict, disp_dict = self.get_training_loss()

            ret_dict = {
                'loss': loss
            }
            return ret_dict, tb_dict, disp_dict
        else:
            pred_dicts, recall_dicts = self.post_processing(batch_dict)
            return pred_dicts, recall_dicts

    def get_training_loss(self):
        disp_dict = {}
        loss = 0
        
        loss_rpn, tb_dict = self.dense_head.get_loss()
        loss_rcnn, tb_dict = self.roi_head.get_loss(tb_dict)

        loss = loss + loss_rpn + loss_rcnn
        
        if hasattr(self.backbone_3d, 'get_loss'):
            loss_backbone3d, tb_dict = self.backbone_3d.get_loss(tb_dict)
            loss += loss_backbone3d
            
        return loss, tb_dict, disp_dict
