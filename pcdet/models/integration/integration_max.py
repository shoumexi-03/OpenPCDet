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
        # 未実装
        return 0