import numpy as np
import torch

from ...utils.spconv_utils import replace_feature, spconv


transform_matrix = [
    [-7.76033938e-01,  6.30395445e-01,  1.62980686e-02,  3.70604252e+01],
    [-6.28552900e-01, -7.75314141e-01,  6.10074928e-02,  7.68650390e+00],
    [ 5.11275041e-02,  3.71212911e-02,  9.97927931e-01, -6.12326037e-01],
    [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]
]

# points_2用
# def transform_coordinates(x_conv_points_2, voxel_size, voxel_scale, point_cloud_range):

#     # 元のグリッド座標を取得
#     indices = x_conv_points_2.indices[:, 1:].cpu().numpy()  # グリッド座標 (batch index を除く)
#     features = x_conv_points_2.features  # 元の特徴量

#     # ボクセルスケールを適用
#     voxel_size = np.array(voxel_size)[[2, 1, 0]]
#     voxel_scale = np.array(voxel_scale)[[2, 1, 0]]
#     voxel_size = voxel_size * voxel_scale

#     # point_cloud_rangeを変換(x,y,z)→(z,y,x)
#     integration_min = np.array(point_cloud_range['integration'][0:3])[[2, 1, 0]]
#     integration_max = np.array(point_cloud_range['integration'][3:6])[[2, 1, 0]]
#     points_2_min = np.array(point_cloud_range['points_2'][0:3])[[2, 1, 0]]

#     # ステップ 1: グリッド座標を物理座標に変換
#     # physical_coords = indices * voxel_size + point_cloud_range['points_2'][0:3] + voxel_size / 2
#     physical_coords = indices * voxel_size + points_2_min + voxel_size / 2
#     # physical_coordsをx,y,zに変換
#     physical_coords = physical_coords[:, [2, 1, 0]]

#     # ステップ 2: 座標系変換を適用
#     physical_coords_h = np.hstack([physical_coords, np.ones((physical_coords.shape[0], 1))])  # 同次座標
#     new_physical_coords = (transform_matrix @ physical_coords_h.T).T[:, :3]  # 新しい物理座標
#     # new_physical_coordsをz,y,xに変換
#     new_physical_coords = new_physical_coords[:, [2, 1, 0]]

#     # ステップ 3: 新しいインデックスを計算
#     # new_spatial_shape = np.ceil((point_cloud_range['integration'][3:6] - point_cloud_range['integration'][0:3]) / voxel_size).astype(int)
#     # new_indices = np.floor((new_physical_coords - point_cloud_range['integration'][0:3]) / voxel_size).astype(int)

#     # grid_size = np.floor((point_cloud_range['integration'][3:6] - point_cloud_range['integration'][0:3]) / voxel_size).astype(int)[[2, 1, 0]]
#     grid_size = np.floor((integration_max - integration_min) / voxel_size).astype(int)
#     # new_indices = np.floor((new_physical_coords - point_cloud_range['integration'][0:3]) / voxel_size).astype(int)[:, [2, 1, 0]]
#     new_indices = np.floor((new_physical_coords - integration_min) / voxel_size).astype(int)
#     # valid_mask = np.ones(indices.shape[0], dtype=bool)
#     valid_mask = np.logical_and.reduce((new_indices >= 0) & (new_indices < grid_size), axis=1)

#     # for i in range(indices.shape[1]):
#     #     # c = np.floor((new_physical_coords[:, i] - point_cloud_range['integration'][i]) / voxel_size[i]).astype(int)
#     #     c = np.floor((new_physical_coords[:, i] - integration_min[i]) / voxel_size[i]).astype(int)
#     #     valid_mask &= (c >= 0) & (c < grid_size[i])
#     #     new_indices[:, i] = c

#     print(f"valid_mask の True の数: {np.sum(valid_mask)}, valid_mask の shape: {valid_mask.shape}")

#     new_indices = new_indices[valid_mask]
#     features = features[valid_mask]
#     new_spatial_shape = grid_size.tolist()
#     batch_indices_filtered = x_conv_points_2.indices[:, :1][valid_mask]

#     # # 範囲外を削除する場合
#     # # 範囲外のフィルタリング
#     # valid_mask = (
#     #     (new_indices >= 0).all(axis=1) &  # インデックスが負でない
#     #     (new_indices < new_spatial_shape).all(axis=1)  # インデックスが空間形状を超えない
#     # )
#     # # 有効なインデックスと対応する特徴量を抽出
#     # new_indices = new_indices[valid_mask]
#     # features = features[valid_mask]

#     # # 範囲外を無視する場合
#     # # 範囲外のチェック
#     # if np.any(new_indices < 0) or np.any(new_indices >= new_spatial_shape):
#     #     raise ValueError("新しいインデックスが範囲外です。point_cloud_range や voxel_size を確認してください。")

#     # ステップ 4: 新しいインデックスを Tensor に変換
#     new_indices_torch = torch.tensor(new_indices, dtype=torch.int32, device=x_conv_points_2.indices.device)

#     # ステップ 5: 新しい SparseConvTensor を作成
#     new_sparse_tensor = spconv.SparseConvTensor(
#         features=features,
#         indices=torch.cat([batch_indices_filtered, new_indices_torch], dim=1),  # バッチ情報を追加
#         spatial_shape=new_spatial_shape,
#         batch_size=x_conv_points_2.batch_size
#     )

#     return new_sparse_tensor

# torch版
def transform_coordinates(x_conv_points_2, voxel_size, voxel_scale, point_cloud_range):
    device = x_conv_points_2.indices.device
    
    # 元のグリッド座標を取得 (バッチインデックスを除く)
    # indices = x_conv_points_2.indices[:, 1:].to(torch.float32)
    indices = x_conv_points_2.indices[:, 1:]
    features = x_conv_points_2.features
    
    # ボクセルスケールを適用
    voxel_size = torch.tensor(voxel_size, dtype=torch.float32, device=device)[[2, 1, 0]]
    voxel_scale = torch.tensor(voxel_scale, dtype=torch.float32, device=device)[[2, 1, 0]]
    voxel_size = voxel_size * voxel_scale
    
    # point_cloud_rangeを変換 (x, y, z) → (z, y, x)
    integration_min = torch.tensor(point_cloud_range['integration'][0:3], dtype=torch.float32, device=device)[[2, 1, 0]]
    integration_max = torch.tensor(point_cloud_range['integration'][3:6], dtype=torch.float32, device=device)[[2, 1, 0]]
    points_2_min = torch.tensor(point_cloud_range['points_2'][0:3], dtype=torch.float32, device=device)[[2, 1, 0]]
    
    # ステップ 1: グリッド座標を物理座標に変換
    physical_coords = indices * voxel_size + points_2_min + voxel_size / 2
    
    # (z, y, x) → (x, y, z)
    physical_coords = physical_coords[:, [2, 1, 0]]
    
    # ステップ 2: 座標系変換を適用
    transform_matrix_torch = torch.tensor(transform_matrix, dtype=torch.float32, device=device)
    physical_coords_h = torch.cat([physical_coords, torch.ones((physical_coords.shape[0], 1), device=device)], dim=1)
    new_physical_coords = (transform_matrix_torch @ physical_coords_h.T).T[:, :3]
    
    # (x, y, z) → (z, y, x)
    new_physical_coords = new_physical_coords[:, [2, 1, 0]]
    
    # ステップ 3: 新しいインデックスを計算
    # grid_size = torch.floor((integration_max - integration_min) / voxel_size).to(torch.int32)
    # grid_size= (integration_max - integration_min) / voxel_size
    # grid_size = torch.round(grid_size).int() + torch.tensor([1, 0, 0], dtype=torch.int32, device=device)
    grid_size = torch.round((integration_max - integration_min) / voxel_size).int()
    grid_size[0] += 1
    # new_indices = torch.floor((new_physical_coords - integration_min) / voxel_size).to(torch.int32)
    new_indices = (new_physical_coords - integration_min) / voxel_size
    new_indices = torch.round(new_indices).int()
    valid_mask = ((new_indices >= 0) & (new_indices < grid_size)).all(dim=1)
    
    # print(f"valid_mask の True の数: {valid_mask.sum().item()}, valid_mask の shape: {valid_mask.shape}")
    
    # フィルタリング
    new_indices = new_indices[valid_mask]
    # features が既に Tensor の場合と numpy 等の場合で安全に処理する
    if not isinstance(features, torch.Tensor):
        features = torch.as_tensor(features, dtype=torch.float32, device=device)
    else:
        features = features.clone().detach().to(device).float()
    features = features[valid_mask]
    # featuresをtorchに
    # features = torch.tensor(features, dtype=torch.float32, device=device)
    new_spatial_shape = grid_size.tolist()
    batch_indices_filtered = x_conv_points_2.indices[:, :1][valid_mask]

    # print(f"new_spatial_shape: {new_spatial_shape}")
    
    # ステップ 5: 新しい SparseConvTensor を作成
    new_sparse_tensor = spconv.SparseConvTensor(
        features=features,
        indices=torch.cat([batch_indices_filtered, new_indices], dim=1),  # バッチ情報を追加
        spatial_shape=new_spatial_shape,
        batch_size=x_conv_points_2.batch_size
    )
    
    return new_sparse_tensor


# points_1用
# def adjust_sparse_tensor_range(x_conv_points_1, voxel_size, voxel_scale, point_cloud_range):
#     # 元のグリッド座標を取得
#     indices = x_conv_points_1.indices[:, 1:].cpu().numpy()  # (batch_index を除く)
#     features = x_conv_points_1.features  # 特徴量

#     # ボクセルスケールを適用
#     voxel_size = np.array(voxel_size)[[2, 1, 0]]
#     voxel_scale = np.array(voxel_scale)[[2, 1, 0]]
#     voxel_size = voxel_size * voxel_scale

#     # point_cloud_rangeを変換(x,y,z)→(z,y,x)
#     integration_min = np.array(point_cloud_range['integration'][0:3])[[2, 1, 0]]
#     integration_max = np.array(point_cloud_range['integration'][3:6])[[2, 1, 0]]
#     points_1_min = np.array(point_cloud_range['points_1'][0:3])[[2, 1, 0]]

#     # 元の物理座標を計算
#     # physical_coords = indices * voxel_size + point_cloud_range['points_1'][0:3] + voxel_size / 2
#     physical_coords = indices * voxel_size + points_1_min + voxel_size / 2

#     # 新しい範囲に基づくインデックスを計算
#     # new_spatial_shape = np.ceil((point_cloud_range['integration'][3:6] - point_cloud_range['integration'][0:3]) / voxel_size).astype(int)
#     # new_indices = np.floor((physical_coords - point_cloud_range['integration'][0:3]) / voxel_size).astype(int)

#     # grid_size = np.floor((point_cloud_range['integration'][3:6] - point_cloud_range['integration'][0:3]) / voxel_size).astype(int)[[2, 1, 0]]
#     grid_size = np.floor((integration_max - integration_min) / voxel_size).astype(int)
#     # new_indices = np.floor((physical_coords - point_cloud_range['integration'][0:3]) / voxel_size).astype(int)[:, [2, 1, 0]]
#     new_indices = np.floor((physical_coords - integration_min) / voxel_size).astype(int)
#     valid_mask = np.ones(indices.shape[0], dtype=bool)

#     for i in range(indices.shape[1]):
#         # c = np.floor((physical_coords[:, i] - point_cloud_range['integration'][i]) / voxel_size[i]).astype(int)
#         c = np.floor((physical_coords[:, i] - integration_min[i]) / voxel_size[i]).astype(int)
#         valid_mask &= (c >= 0) & (c < grid_size[i])
#         new_indices[:, i] = c

#     new_indices = new_indices[valid_mask]
#     features = features[valid_mask]
#     new_spatial_shape = grid_size.tolist()
#     batch_indices_filtered = x_conv_points_1.indices[:, :1][valid_mask]

#     # # 範囲外を削除する場合
#     # # 範囲外のフィルタリング
#     # valid_mask = (
#     #     (new_indices >= 0).all(axis=1) &  # インデックスが負でない
#     #     (new_indices < new_spatial_shape).all(axis=1)  # インデックスが空間形状を超えない
#     # )
#     # # 有効なインデックスと対応する特徴量を抽出
#     # new_indices = new_indices[valid_mask]
#     # features = features[valid_mask]

#     # # 範囲外を無視する場合
#     # # 範囲外のチェック
#     # if np.any(new_indices < 0) or np.any(new_indices >= new_spatial_shape):
#     #     raise ValueError("新しいインデックスが範囲外です。point_cloud_range や voxel_size を確認してください。")

#     # 新しいインデックスを Tensor に変換
#     new_indices_torch = torch.tensor(new_indices, dtype=torch.int32, device=x_conv_points_1.indices.device)

#     # 新しい SparseConvTensor を作成
#     new_sparse_tensor = spconv.SparseConvTensor(
#         features=features,
#         # indices=torch.cat([x_conv_points_1.indices[:, :1], new_indices_torch], dim=1),  # バッチ情報を追加
#         indices=torch.cat([batch_indices_filtered, new_indices_torch], dim=1),  # バッチ情報を追加
#         spatial_shape=new_spatial_shape,
#         batch_size=x_conv_points_1.batch_size
#     )

#     return new_sparse_tensor

# torch版
def adjust_sparse_tensor_range(x_conv_points_1, voxel_size, voxel_scale, point_cloud_range):
    device = x_conv_points_1.indices.device
    
    # 元のグリッド座標を取得 (バッチインデックスを除く)
    # indices = x_conv_points_1.indices[:, 1:].to(torch.float32)
    indices = x_conv_points_1.indices[:, 1:]
    features = x_conv_points_1.features
    
    # ボクセルスケールを適用
    voxel_size = torch.tensor(voxel_size, dtype=torch.float32, device=device)[[2, 1, 0]]
    voxel_scale = torch.tensor(voxel_scale, dtype=torch.float32, device=device)[[2, 1, 0]]
    voxel_size = voxel_size * voxel_scale
    
    # point_cloud_rangeを変換 (x, y, z) → (z, y, x)
    integration_min = torch.tensor(point_cloud_range['integration'][0:3], dtype=torch.float32, device=device)[[2, 1, 0]]
    integration_max = torch.tensor(point_cloud_range['integration'][3:6], dtype=torch.float32, device=device)[[2, 1, 0]]
    points_1_min = torch.tensor(point_cloud_range['points_1'][0:3], dtype=torch.float32, device=device)[[2, 1, 0]]
    
    # 元の物理座標を計算
    physical_coords = indices * voxel_size + points_1_min + voxel_size / 2
    
    # 新しい範囲に基づくインデックスを計算
    # grid_size = torch.floor((integration_max - integration_min) / voxel_size).to(torch.int32)
    # grid_size = (integration_max - integration_min) / voxel_size
    # grid_size = torch.round(grid_size).int() + torch.tensor([1, 0, 0], dtype=torch.int32, device=device)
    grid_size = torch.round((integration_max - integration_min) / voxel_size).int()
    grid_size[0] += 1
    # new_indices = torch.floor((physical_coords - integration_min) / voxel_size).to(torch.int32)
    new_indices = (physical_coords - integration_min) / voxel_size
    new_indices = torch.round(new_indices).int()
    valid_mask = ((new_indices >= 0) & (new_indices < grid_size)).all(dim=1)

    # print(f"valid_mask の True の数: {valid_mask.sum().item()}, valid_mask の shape: {valid_mask.shape}")
    
    # フィルタリング
    new_indices = new_indices[valid_mask]
    # features が既に Tensor の場合と numpy 等の場合で安全に処理する
    if not isinstance(features, torch.Tensor):
        features = torch.as_tensor(features, dtype=torch.float32, device=device)
    else:
        features = features.clone().detach().to(device).float()
    features = features[valid_mask]
    batch_indices_filtered = x_conv_points_1.indices[:, :1][valid_mask]
    new_spatial_shape = grid_size.tolist()
    
    # 新しい SparseConvTensor を作成
    new_sparse_tensor = spconv.SparseConvTensor(
        features=features,
        indices=torch.cat([batch_indices_filtered, new_indices], dim=1),  # バッチ情報を追加
        spatial_shape=new_spatial_shape,
        batch_size=x_conv_points_1.batch_size
    )
    
    return new_sparse_tensor
