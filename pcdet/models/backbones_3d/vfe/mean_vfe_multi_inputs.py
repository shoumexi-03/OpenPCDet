import torch
import os

# デバッグ用: このモジュールを読み込んだら可視化を有効にする（強制的に '1' を設定）
os.environ['VISUALIZE_TRANSFORM'] = '0'

from .vfe_template import VFETemplate

# Open3D 可視化ユーティリティを tools.visual_utils のパスからインポート（明示指定）
try:
    import tools.visual_utils.open3d_vis_utils as V
except Exception:
    V = None


class MeanVFE_Multi_Inputs(VFETemplate):
    def __init__(self, model_cfg, num_point_features, **kwargs):
        super().__init__(model_cfg=model_cfg)
        self.num_point_features = num_point_features

    def get_output_feature_dim(self):
        return self.num_point_features

    def forward(self, batch_dict, **kwargs):
        """
        引数:
            batch_dict:
                voxels: (num_voxels, max_points_per_voxel, C)
                voxel_num_points: （オプション）(num_voxels)
                voxel_coords: （オプション）(num_voxels, 4)
            **kwargs:

        戻り値:
            vfe_features: (num_voxels, C)
        """
        # print("MeanVFE_Multi_Inputs forward")

        # INPUT_INDEX の代わりに明示的に 'points_1' を使う
        voxel_features = batch_dict['voxels_points_1']
        voxel_num_points = batch_dict['voxel_num_points_points_1']
        points_mean = voxel_features[:, :, :].sum(dim=1, keepdim=False)
        normalizer = torch.clamp_min(voxel_num_points.view(-1, 1), min=1.0).type_as(voxel_features)
        points_mean = points_mean / normalizer
        batch_dict['voxel_features'] = points_mean.contiguous()
        batch_dict['voxels'] = voxel_features
        batch_dict['voxel_num_points'] = voxel_num_points
        batch_dict['voxel_coords'] = batch_dict['voxel_coords_points_1']

        # print("MeanVFE_Multi_Inputs: voxel_features shape:", batch_dict['voxel_features'].shape)
        # print("MeanVFE_Multi_Inputs: voxel_num_points shape:", batch_dict['voxel_num_points'].shape)
        # print("MeanVFE_Multi_Inputs: voxel_coords shape:", batch_dict['voxel_coords'].shape)
        # print("MeanVFE_Multi_Inputs: voxels shape:", batch_dict['voxels'].shape)

        # batch_dictから不要なキーを削除
        del batch_dict[f'voxels_points_1']
        del batch_dict[f'voxels_points_2']
        del batch_dict[f'voxel_num_points_points_1']
        del batch_dict[f'voxel_num_points_points_2']
        del batch_dict[f'voxel_coords_points_1']
        del batch_dict[f'voxel_coords_points_2']

        return batch_dict
