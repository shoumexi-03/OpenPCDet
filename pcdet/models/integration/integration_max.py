import torch
import torch.nn as nn
import torch_scatter

from ...utils.spconv_utils import replace_feature, spconv

from .transform_coordinates import transform_coordinates, adjust_sparse_tensor_range

class Integration_Max(nn.Module):
    def __init__(self, model_cfg, voxel_size, point_cloud_range, num_point_features, **kwargs):
        super().__init__()
        self.model_cfg = model_cfg
        self.voxel_size = voxel_size
        self.point_cloud_range = point_cloud_range
        self.num_point_features = num_point_features

    def forward(self, batch_dict, **kwargs):
        # print('Integration_Max forward')
        # num_points_featuresが一致しているか確認
        assert self.num_point_features['points_1'] == self.num_point_features['points_2']
        # num_points_features['integration']に設定
        self.num_point_features['integration'] = self.num_point_features['points_1']

        x_conv_points_1 = batch_dict['x_conv1_points_1']
        x_conv_points_2 = batch_dict['x_conv1_points_2']

        # print(f'Type of x_conv_points_1: {type(x_conv_points_1)}')
        # print(f'Type of x_conv_points_2: {type(x_conv_points_2)}')

        # print(f'voxel_size: {self.voxel_size}')
        # print(f'voxel_scale: {self.model_cfg.VOXEL_SCALE}')

        # print(f'x_conv_points_1.spatial_shape: {x_conv_points_1.spatial_shape}')
        # print(f'x_conv_points_2.spatial_shape: {x_conv_points_2.spatial_shape}')

        # print(f'x_conv_points_1.features.shape: {x_conv_points_1.features.shape}')
        # print(f'x_conv_points_2.features.shape: {x_conv_points_2.features.shape}')

        # print(f'x_conv_points_1.indices.shape: {x_conv_points_1.indices.shape}')
        # print(f'x_conv_points_2.indices.shape: {x_conv_points_2.indices.shape}')

        # # csvファイルに保存
        # import csv
        # file_path_features = '../../tmp/20250212/x_conv_points_1_features.csv'
        # file_path_indices = '../../tmp/20250212/x_conv_points_1_indices.csv'
        # with open(file_path_features, 'w') as f:
        #     writer = csv.writer(f)
        #     writer.writerows(x_conv_points_1.features.cpu().numpy())
        # with open(file_path_indices, 'w') as f:
        #     writer = csv.writer(f)
        #     writer.writerows(x_conv_points_1.indices.cpu().numpy())

        # points_1の範囲を調整
        x_conv_points_1_adjusted = adjust_sparse_tensor_range(x_conv_points_1, self.voxel_size, self.model_cfg.VOXEL_SCALE, self.point_cloud_range)

        # points_2を座標変換して範囲を調整
        x_conv_points_2_adjusted = transform_coordinates(x_conv_points_2, self.voxel_size, self.model_cfg.VOXEL_SCALE, self.point_cloud_range)

        # 2つの SparseConvTensor を最大値で統合
        # spatial_shape は同じである必要がある
        # print(f'x_conv_points_1_adjusted.spatial_shape: {x_conv_points_1_adjusted.spatial_shape}')
        # print(f'x_conv_points_2_adjusted.spatial_shape: {x_conv_points_2_adjusted.spatial_shape}')
        assert x_conv_points_1_adjusted.spatial_shape == x_conv_points_2_adjusted.spatial_shape

        # print(f'x_conv_points_1_adjusted.features.shape: {x_conv_points_1_adjusted.features.shape}')
        # print(f'x_conv_points_2_adjusted.features.shape: {x_conv_points_2_adjusted.features.shape}')

        # print(f'x_conv_points_1_adjusted.indices.shape: {x_conv_points_1_adjusted.indices.shape}')
        # print(f'x_conv_points_2_adjusted.indices.shape: {x_conv_points_2_adjusted.indices.shape}')

        # indicesとfeaturesを結合
        # all_indices = torch.cat([x_conv_points_1_adjusted.indices, x_conv_points_2_adjusted.indices], dim=0)
        all_indices = torch.vstack([x_conv_points_1_adjusted.indices, x_conv_points_2_adjusted.indices])
        # all_features = torch.cat([x_conv_points_1_adjusted.features, x_conv_points_2_adjusted.features], dim=0)
        all_features = torch.vstack([x_conv_points_1_adjusted.features, x_conv_points_2_adjusted.features])

        # # all_featuresの最大最小値を確認
        # print(f'all_features.min(): {all_features.min()}')
        # print(f'all_features.max(): {all_features.max()}')

        # 一意なindicesを取得し、各indicesの位置を逆参照
        unique_indices, inverse_indices = torch.unique(all_indices, return_inverse=True, dim=0)

        # deviceを取得
        # print(f'all_features.device: {all_features.device}')
        # print(f'unique_indices.device: {unique_indices.device}')

        # print(f'all_features shape: {all_features.shape}')
        # print(f'inverse_indices shape: {inverse_indices.shape}')
        # print(f'inverse_indices unique values: {torch.unique(inverse_indices)}')

        # 一意なindicesの数とfeatureの次元数を取得
        num_unique = unique_indices.size(0) # 一意なindicesの数
        feature_dim = all_features.size(1) # featureの次元数

        # 一意なindicesの数だけのゼロテンソルを作成
        merged_features = torch.zeros((num_unique, feature_dim), dtype=all_features.dtype, device=all_features.device)

        # torch.scatter_reduce で最大値を取得
        # merged_features.scatter_reduce(dim=0, index=inverse_indices.unsqueeze(-1).expand(-1, feature_dim), src=all_features, reduce='amax')
        merged_features, _ = torch_scatter.scatter_max(all_features, inverse_indices, dim=0)

        # # merged_featuresの最大最小値を確認
        # print(f'merged_features.min(): {merged_features.min()}')
        # print(f'merged_features.max(): {merged_features.max()}')

        # 統合した SparseConvTensor を作成
        x_conv_points = spconv.SparseConvTensor(merged_features, unique_indices, x_conv_points_1_adjusted.spatial_shape, x_conv_points_1_adjusted.batch_size)

        # print(f'Type of x_conv_points: {type(x_conv_points)}')

        # print(f'x_conv_points.features.shape: {x_conv_points.features.shape}')
        # print(f'x_conv_points.indices.shape: {x_conv_points.indices.shape}')

        # # csvファイルに保存
        # import csv
        # file_path_features = '../../tmp/20250212/x_conv_points_features.csv'
        # file_path_indices = '../../tmp/20250212/x_conv_points_indices.csv'
        # with open(file_path_features, 'w') as f:
        #     writer = csv.writer(f)
        #     writer.writerows(x_conv_points.features.cpu().numpy())
        # with open(file_path_indices, 'w') as f:
        #     writer = csv.writer(f)
        #     writer.writerows(x_conv_points.indices.cpu().numpy())

        # batch_dictに追加
        batch_dict['x_conv1'] = x_conv_points

        return batch_dict