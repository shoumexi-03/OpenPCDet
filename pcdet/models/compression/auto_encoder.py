import numpy as np
import torch
import torch.nn as nn

from ...utils.spconv_utils import spconv


class Encoder(nn.Module):
    def __init__(self, model_cfg, **kwargs):
        super().__init__()
        self.model_cfg = model_cfg

        self.encoded_channels = int(round(16 * model_cfg.BOTTLENECK_RATIO))

        self.enc = spconv.SparseSequential(
            spconv.SubMConv3d(16, self.encoded_channels, kernel_size=1, bias=False, indice_key='ae1'),
        )

    def forward(self, batch_dict, **kwargs):
        """batch_dict を受け取り、指定されたキーがあれば圧縮して同じキーを上書きします。
        対象キーは固定で 'x_conv1_points_1' と 'x_conv1_points_2' です。
        """
        # print("Encoded channels:", self.encoded_channels)
        target_keys = ["x_conv1_points_1", "x_conv1_points_2"]
        for key in target_keys:
            if key in batch_dict:
                sparse_tensor = batch_dict[key]
                encodered_tensor = self.enc(sparse_tensor)
                batch_dict[key] = encodered_tensor
        return batch_dict


class Decoder(nn.Module):
    def __init__(self, model_cfg, **kwargs):
        super().__init__()
        self.model_cfg = model_cfg

        self.encoded_channels = int(round(16 * model_cfg.BOTTLENECK_RATIO))

        self.dec = spconv.SparseSequential(
            spconv.SubMConv3d(self.encoded_channels, 16, kernel_size=1, bias=False, indice_key='ae1'),
        )
    
    def forward(self, batch_dict, **kwargs):
        """batch_dict を受け取り、指定されたキーがあれば復元して同じキーを上書きします。
        対象キーは固定で 'x_conv1_points_1' と 'x_conv1_points_2' です。
        """
        # print("Encoded channels:", self.encoded_channels)
        target_keys = ["x_conv1_points_1", "x_conv1_points_2"]
        for key in target_keys:
            if key in batch_dict:
                sparse_tensor = batch_dict[key]
                decodered_tensor = self.dec(sparse_tensor)
                batch_dict[key] = decodered_tensor
        return batch_dict
