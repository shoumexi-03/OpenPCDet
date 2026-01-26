import torch
import os

# デバッグ用: このモジュールを読み込んだら可視化を有効にする（強制的に '1' を設定）
os.environ['VISUALIZE_TRANSFORM'] = '1'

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

        # # 入力インデックスを決定（正しい複数形キー INPUT_INDICES を優先し、なければ互換のため INPUT_INDEX を使用）
        # input_indices = None
        # if hasattr(self.model_cfg, 'INPUT_INDICES') and self.model_cfg.INPUT_INDICES is not None:
        #     input_indices = list(self.model_cfg.INPUT_INDICES)
        # elif hasattr(self.model_cfg, 'INPUT_INDEX') and self.model_cfg.INPUT_INDEX is not None:
        #     # 互換性のための単一インデックス
        #     input_indices = [self.model_cfg.INPUT_INDEX]
        # else:
        #     raise AttributeError('モデル設定に INPUT_INDICES（推奨）または INPUT_INDEX（互換）が必要です')

        # device = None
        # combined_voxels = []
        # combined_num_points = []
        # combined_coords = []

        # # 必要なら座標変換行列を遅延インポート
        # transform_matrix = None
        # for idx_name in input_indices:
        #     vox_key = f'voxels_{idx_name}'
        #     nump_key = f'voxel_num_points_{idx_name}'
        #     coord_key = f'voxel_coords_{idx_name}'

        #     if vox_key not in batch_dict or nump_key not in batch_dict or coord_key not in batch_dict:
        #         raise KeyError(f"batch_dict に期待するキーがありません: '{vox_key}', '{coord_key}', '{nump_key}' を確認してください")

        #     vox = batch_dict[vox_key]
        #     nump = batch_dict[nump_key]
        #     coords = batch_dict[coord_key]
        #     print(f"Processing input index: {idx_name}")
        #     print(f"vox shape: {vox.shape}, nump shape: {nump.shape}, coords shape: {coords.shape}")
        #     print(f"vox: {vox}, nump: {nump}, coords: {coords}")

        #     if device is None:
        #         device = vox.device if isinstance(vox, torch.Tensor) else torch.device('cpu')

        #     # テンソルに変換
        #     if not isinstance(vox, torch.Tensor):
        #         vox = torch.as_tensor(vox, device=device)
        #     if not isinstance(nump, torch.Tensor):
        #         nump = torch.as_tensor(nump, device=device)

        #     # voxel_coords は通常 numpy で (N,4) または (N,3) の形。torch の int tensor にする
        #     if not isinstance(coords, torch.Tensor):
        #         coords = torch.as_tensor(coords, device=device)
        #     coords = coords.int()

        #     # # points_2 に対しては座標変換を適用（先頭3チャネル: x,y,z のみ）
        #     # if str(idx_name).endswith('points_2') or idx_name == 'points_2':
        #     #     try:
        #     #         from pcdet.models.integration.transform_coordinates import transform_matrix as _tm
        #     #     except Exception:
        #     #         _tm = None
        #     #         print("座標変換行列のインポートに失敗しました")
        #     #     if _tm is not None:
        #     #         if transform_matrix is None:
        #     #             transform_matrix = torch.tensor(_tm, dtype=torch.float32, device=device)
        #     #         # vox の形状: (Nvox, Npoints, C)
        #     #         if vox.numel() > 0 and vox.size(-1) >= 3:
        #     #             coords_pts = vox[:, :, :3].contiguous()
        #     #             b, p, c = coords_pts.shape
        #     #             coords_h = torch.cat([coords_pts.view(-1, 3), torch.ones((b * p, 1), device=device)], dim=1)  # (b*p,4)
        #     #             new_coords_pts = (transform_matrix @ coords_h.t()).t()[:, :3]
        #     #             new_coords_pts = new_coords_pts.view(b, p, 3)
        #     #             vox = torch.cat([new_coords_pts, vox[:, :, 3:]], dim=2) if vox.size(-1) > 3 else new_coords_pts

        #     #             # 注意: voxel_coords はグリッド座標であり、ここではデータプロセッサ側で必要に応じて再計算される想定。

        #     combined_voxels.append(vox)
        #     combined_num_points.append(nump.view(-1))
        #     combined_coords.append(coords)

        # # デバッグ可視化: 環境変数 VISUALIZE_TRANSFORM=1 のとき、points_1 のみを可視化（以前は points_2 も可視化していた）
        # try:
        #     if os.environ.get('VISUALIZE_TRANSFORM') == '1' and 'points_1' in batch_dict and V is not None:
        #         pts1 = batch_dict['points_1']
        #         # Tensor でなければ変換
        #         if not isinstance(pts1, torch.Tensor):
        #             pts1_t = torch.as_tensor(pts1, device=device)
        #         else:
        #             pts1_t = pts1.to(device)

        #         # デバッグ情報出力
        #         try:
        #             print(f"[VIS_DEBUG] VISUALIZE_TRANSFORM={os.environ.get('VISUALIZE_TRANSFORM')}")
        #             print(f"[VIS_DEBUG] has points_1={ 'points_1' in batch_dict }")
        #             print(f"[VIS_DEBUG] V is None? {V is None}")
        #             try:
        #                 print(f"[VIS_DEBUG] pts1 shape: {tuple(pts1_t.shape)}")
        #             except Exception:
        #                 pass
        #         except Exception:
        #             pass

        #         # # points_1 とダミー1点 (points_2 の代わり) を可視化
        #         # try:
        #         #     print("points_1 の可視化を行います（points_2 の代わりにダミー1点を使用）")
        #         #     print(f"pts1_t shape: {pts1_t.shape}")
        #         #     # ダミー点を作成（原点）。pts1_t の dtype/device に合わせる
        #         #     pts2_dummy = torch.zeros((1, 3), device=device, dtype=pts1_t.dtype)
        #         #     V.draw_scenes(points_1=pts1_t[:, 1:], points_2=pts2_dummy)
        #         # except Exception:
        #         #     print("Open3D による points 可視化に失敗しました")
        #         #     pass
        # except Exception:
        #     pass

        # # 特徴次元が一致するか確認
        # feat_dims = [v.size(-1) for v in combined_voxels]
        # for d in feat_dims:
        #     assert d == feat_dims[0], f'入力間で特徴次元が一致しません: {feat_dims}'

        # # ボクセル次元で単純連結
        # voxels_all = torch.cat(combined_voxels, dim=0)
        # voxel_num_points_all = torch.cat(combined_num_points, dim=0)
        # voxel_coords_all = torch.cat(combined_coords, dim=0).int()

        # # 基本的な整合性チェック
        # assert voxels_all.shape[0] == voxel_num_points_all.shape[0] == voxel_coords_all.shape[0], \
        #     f"連結後の要素数が一致しません: voxels={voxels_all.shape[0]}, num_points={voxel_num_points_all.shape[0]}, coords={voxel_coords_all.shape[0]}"

        # # デフォルトのキー名で保存（サフィックス無し）
        # batch_dict['voxels'] = voxels_all
        # batch_dict['voxel_num_points'] = voxel_num_points_all
        # batch_dict['voxel_coords'] = voxel_coords_all

        # # 元の MeanVFE の処理: ボクセルごとの平均を計算
        # points_mean = voxels_all.sum(dim=1)
        # normalizer = torch.clamp_min(voxel_num_points_all.view(-1, 1), min=1.0).type_as(voxels_all)
        # points_mean = points_mean / normalizer
        # batch_dict['voxel_features'] = points_mean.contiguous()

        voxel_features, voxel_num_points = batch_dict['voxels_points_1'], batch_dict['voxel_num_points_points_1']
        points_mean = voxel_features[:, :, :].sum(dim=1, keepdim=False)
        normalizer = torch.clamp_min(voxel_num_points.view(-1, 1), min=1.0).type_as(voxel_features)
        points_mean = points_mean / normalizer
        batch_dict['voxel_features'] = points_mean.contiguous()
        batch_dict['voxels'] = voxel_features
        batch_dict['voxel_num_points'] = voxel_num_points
        batch_dict['voxel_coords'] = batch_dict[f'voxel_coords_points_1']

        # batch_dictから不要なキーを削除
        del batch_dict[f'voxels_points_1']
        del batch_dict[f'voxels_points_2']
        del batch_dict[f'voxel_num_points_points_1']
        del batch_dict[f'voxel_num_points_points_2']
        del batch_dict[f'voxel_coords_points_1']
        del batch_dict[f'voxel_coords_points_2']

        return batch_dict
