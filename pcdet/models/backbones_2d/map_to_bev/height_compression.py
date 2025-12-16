import torch
import torch.nn as nn


class HeightCompression(nn.Module):
    def __init__(self, model_cfg, **kwargs):
        super().__init__()
        self.model_cfg = model_cfg
        self.num_bev_features = self.model_cfg.NUM_BEV_FEATURES

    def forward(self, batch_dict):
        """
        Args:
            batch_dict:
                encoded_spconv_tensor: sparse tensor
        Returns:
            batch_dict:
                spatial_features:

        """
        encoded_spconv_tensor = batch_dict['encoded_spconv_tensor']
        spatial_features = encoded_spconv_tensor.dense()
        N, C, D, H, W = spatial_features.shape
        # print(f'spatial_features.shape: {spatial_features.shape}')
        spatial_features = spatial_features.view(N, C * D, H, W)

        # デバッグ出力（副作用なし）
        try:
            sf = spatial_features
            # print(f"[HeightCompression] spatial_features shape: {sf.shape}, min: {float(sf.min()):.6f}, max: {float(sf.max()):.6f}, mean: {float(sf.mean()):.6f}, std: {float(sf.std()):.6f}")
        except Exception as _e:
            # print(f"[HeightCompression] debug print failed: {_e}")
            pass

        batch_dict['spatial_features'] = spatial_features
        batch_dict['spatial_features_stride'] = batch_dict['encoded_spconv_tensor_stride']
        return batch_dict
