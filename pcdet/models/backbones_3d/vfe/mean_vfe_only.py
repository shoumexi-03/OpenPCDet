import torch

from .vfe_template import VFETemplate


class MeanVFE_Only(VFETemplate):
    def __init__(self, model_cfg, num_point_features, **kwargs):
        super().__init__(model_cfg=model_cfg)
        self.num_point_features = num_point_features

    def get_output_feature_dim(self):
        return self.num_point_features

    def forward(self, batch_dict, **kwargs):
        """
        Args:
            batch_dict:
                voxels: (num_voxels, max_points_per_voxel, C)
                voxel_num_points: optional (num_voxels)
            **kwargs:

        Returns:
            vfe_features: (num_voxels, C)
        """
        
        # # batch_dict内のキーを確認
        # print(batch_dict.keys())
        # print(f"Processing input index: {self.model_cfg.INPUT_INDEX}")

        voxel_features, voxel_num_points = batch_dict[f'voxels_{self.model_cfg.INPUT_INDEX}'], batch_dict[f'voxel_num_points_{self.model_cfg.INPUT_INDEX}']
        points_mean = voxel_features[:, :, :].sum(dim=1, keepdim=False)
        normalizer = torch.clamp_min(voxel_num_points.view(-1, 1), min=1.0).type_as(voxel_features)
        points_mean = points_mean / normalizer
        batch_dict['voxel_features'] = points_mean.contiguous()
        batch_dict['voxels'] = voxel_features
        batch_dict['voxel_num_points'] = voxel_num_points
        batch_dict['voxel_coords'] = batch_dict[f'voxel_coords_{self.model_cfg.INPUT_INDEX}']

        # batch_dictから不要なキーを削除
        del batch_dict[f'voxels_points_1']
        del batch_dict[f'voxels_points_2']
        del batch_dict[f'voxel_num_points_points_1']
        del batch_dict[f'voxel_num_points_points_2']
        del batch_dict[f'voxel_coords_points_1']
        del batch_dict[f'voxel_coords_points_2']

        return batch_dict
