import torch
import torch.nn as nn
import torch_scatter

from ...utils.spconv_utils import replace_feature, spconv

from .transform_coordinates import transform_coordinates, adjust_sparse_tensor_range

class Integration_Conv(nn.Module):
    def __init__(self, model_cfg, voxel_size, point_cloud_range, num_point_features, **kwargs):
        super().__init__()
        self.model_cfg = model_cfg
        self.voxel_size = voxel_size
        self.point_cloud_range = point_cloud_range
        self.num_point_features = num_point_features
        print(f'num_point_features: {num_point_features}')

        C = 16

        # self.merge_conv = spconv.SubMConv3d(
        #     in_channels=2 * num_point_features['points_1'],  # 2倍に増えた特徴次元
        #     out_channels=num_point_features['points_1'],     # 元の特徴次元に戻す
        #     kernel_size=model_cfg.KERNEL_SIZE,   # カーネルサイズ
        #     padding=model_cfg.PADDING,           # パディング
        #     bias=False,
        #     indice_key="subm_merge"
        # )
        self.merge_conv = spconv.SubMConv3d(
            in_channels=2 * C,  # 2倍に増えた特徴次元
            out_channels=C,     # 元の特徴次元に戻す
            kernel_size=model_cfg.KERNEL_SIZE,   # カーネルサイズ
            padding=model_cfg.PADDING,           # パディング
            bias=False,
            indice_key="subm_merge"
        )


    def forward(self, batch_dict, **kwargs):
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

        # indicesを統合
        merged_indices = torch.cat([x_conv_points_1_adjusted.indices, x_conv_points_2_adjusted.indices], dim=0)

        # 一意なindicesを取得し、各indicesの位置を逆参照
        unique_indices, inverse_indices = torch.unique(merged_indices, return_inverse=True, dim=0)

        # print(f'inverse_indices shape: {inverse_indices.shape}')
        # print(f'inverse_indices unique values: {torch.unique(inverse_indices)}')

        # 一意なindicesの数とfeatureの次元数を取得
        num_unique = unique_indices.shape[0] # 一意なindicesの数
        feature_dim = x_conv_points_1_adjusted.features.shape[1] # featureの次元数

        # 0埋めのfeaturesを作成
        merged_features = torch.zeros((num_unique, 2 * feature_dim), device=x_conv_points_1_adjusted.features.device, dtype=x_conv_points_1_adjusted.features.dtype)

        # inverse_indicesを使ってfeaturesを埋める
        merged_features[:, :feature_dim] = torch_scatter.scatter_add(
            src=torch.cat([x_conv_points_1_adjusted.features, torch.zeros_like(x_conv_points_2_adjusted.features)], dim=0),
            index=inverse_indices,
            dim=0,
            out=torch.zeros((num_unique, feature_dim), device=x_conv_points_1_adjusted.features.device)
        )

        merged_features[:, feature_dim:] = torch_scatter.scatter_add(
            src=torch.cat([torch.zeros_like(x_conv_points_1_adjusted.features), x_conv_points_2_adjusted.features], dim=0),
            index=inverse_indices,
            dim=0,
            out=torch.zeros((num_unique, feature_dim), device=x_conv_points_2_adjusted.features.device)
        )

        # 統合した SparseConvTensor を作成
        merged_tensor = spconv.SparseConvTensor(
            features=merged_features,
            indices=unique_indices,
            spatial_shape=x_conv_points_1_adjusted.spatial_shape,
            batch_size=max(x_conv_points_1_adjusted.batch_size, x_conv_points_2_adjusted.batch_size)
        )

        # 特徴を統合
        x_conv_points = self.merge_conv(merged_tensor) # 2C -> C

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