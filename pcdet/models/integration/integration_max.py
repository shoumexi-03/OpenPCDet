import torch

from ...utils.spconv_utils import replace_feature, spconv

from .transform_coordinates import transform_coordinates, adjust_sparse_tensor_range

class Integration_Max():
    def __init__(self, model_cfg, voxel_size, point_cloud_range, **kwargs):
        self.model_cfg = model_cfg
        self.voxel_size = voxel_size
        self.point_cloud_range = point_cloud_range

    def forward(self, batch_dict, **kwargs):
        x_conv_points_1 = batch_dict['x_conv1_points_1']
        x_conv_points_2 = batch_dict['x_conv1_points_2']

        # points_1の範囲を調整
        x_conv_points_1_adjusted = adjust_sparse_tensor_range(x_conv_points_1, self.voxel_size, self.model_cfg.VOXEL_SCALE, self.point_cloud_range)

        # points_2を座標変換して範囲を調整
        x_conv_points_2_adjusted = transform_coordinates(x_conv_points_2, self.voxel_size, self.model_cfg.VOXEL_SCALE, self.point_cloud_range)

        # 2つの SparseConvTensor を最大値で統合
        # spatial_shape は同じである必要がある
        assert x_conv_points_1_adjusted.spatial_shape == x_conv_points_2_adjusted.spatial_shape

        # indicesとfeaturesを結合
        all_indices = torch.cat([x_conv_points_1_adjusted.indices, x_conv_points_2_adjusted.indices], dim=0)
        all_features = torch.cat([x_conv_points_1_adjusted.features, x_conv_points_2_adjusted.features], dim=0)

        # 一意なindicesを取得し、各indicesの位置を逆参照
        unique_indices, inverse_indices = torch.unique(all_indices, return_inverse=True, dim=0)

        # 一意なindicesの数とfeatureの次元数を取得
        num_unique = unique_indices.size(0) # 一意なindicesの数
        feature_dim = all_features.size(1) # featureの次元数

        # 一意なindicesの数だけのゼロテンソルを作成
        merged_features = torch.zeros((num_unique, feature_dim), dtype=all_features.dtype, device=all_features.device)

        # torch.scatter_reduce で最大値を取得
        merged_features.scatter_reduce(dim=0, index=inverse_indices.unsqueeze(-1).expand(-1, feature_dim), src=all_features, reduce='amax')

        # 統合した SparseConvTensor を作成
        x_conv_points = spconv.SparseConvTensor(merged_features, unique_indices, x_conv_points_1_adjusted.spatial_shape, x_conv_points_1_adjusted.batch_size)

        return x_conv_points