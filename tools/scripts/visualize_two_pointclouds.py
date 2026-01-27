#!/usr/bin/env python3
"""
簡易可視化スクリプト
- 2つの点群ファイルを読み込み、visual_utils.open3d_vis_utils.V.draw_scenes で表示します
- 対応フォーマット: .bin (float32) または .npy
- デフォルトは point_dim=4（先頭が batch_id の場合が多い）

使い方例:
  python tools/scripts/visualize_two_pointclouds.py --pc1 /path/to/pc1.bin --pc2 /path/to/pc2.bin
  python tools/scripts/visualize_two_pointclouds.py --pc1 p1.npy --pc2 p2.npy --point_dim 5 --batch_first

注意: このスクリプトはリポジトリ内の visual_utils.open3d_vis_utils の draw_scenes を利用します。
"""

import argparse
from pathlib import Path
import numpy as np

# visual_utils の import
try:
    # リポジトリルートから実行する場合は tools パッケージ経由で import するのが確実
    from tools.visual_utils import open3d_vis_utils as V
except Exception:
    try:
        # スクリプトを tools/ ディレクトリから直接実行した場合などの互換性確保
        from visual_utils import open3d_vis_utils as V
    except Exception as e:
        V = None
        _IMPORT_ERR = e


def load_points(path: Path, point_dim: int = 4, batch_first: bool = False):
    """.bin または .npy から点群を読み込み、(N,3) の座標配列を返す。
    - point_dim: 1 点あたりの float 数
    - batch_first: True のとき先頭要素を batch_id とみなして座標は cols 1..3 を使用
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"file not found: {path}")

    if path.suffix == '.npy':
        arr = np.load(str(path))
        arr = arr.astype(np.float32)
        # arr が (N, >=3) であることを仮定
    else:
        # バイナリは float32 を想定
        raw = np.fromfile(str(path), dtype=np.float32)
        if raw.size == 0:
            return np.zeros((0, 3), dtype=np.float32)
        if raw.size % point_dim != 0:
            # 形状が合わない場合は試行的に point_dim=4 で reshape を試みる
            raise ValueError(f"file size {raw.size} is not divisible by point_dim={point_dim} for {path}")
        arr = raw.reshape(-1, point_dim)

    if arr.ndim != 2 or arr.shape[1] < 3:
        raise ValueError(f"unexpected point array shape: {arr.shape}")

    if batch_first:
        if arr.shape[1] < 4:
            raise ValueError('batch_first=True のとき point_dim は >=4 である必要があります')
        coords = arr[:, 1:4]
    else:
        coords = arr[:, 0:3]

    return coords.astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description='Visualize two pointclouds using V.draw_scenes')
    parser.add_argument('--pc1', required=True, help='path to first pointcloud (.bin or .npy)')
    parser.add_argument('--pc2', required=False, default=None, help='path to second pointcloud (.bin or .npy). if omitted, a single dummy point is used')
    parser.add_argument('--point_dim', type=int, default=4, help='number of floats per point for .bin files (default:4)')
    parser.add_argument('--batch_first', action='store_true', help='treat first float as batch id (default: False)')
    args = parser.parse_args()

    if V is None:
        print('visual_utils.open3d_vis_utils が import できません。詳細:', _IMPORT_ERR)
        raise SystemExit(1)

    pc1_path = Path(args.pc1)

    # load first pointcloud
    pc1 = load_points(pc1_path, point_dim=args.point_dim, batch_first=args.batch_first)

    # second pointcloud may be omitted: use dummy single point at origin in that case
    if args.pc2 is None:
        pc2 = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
    else:
        pc2_path = Path(args.pc2)
        pc2 = load_points(pc2_path, point_dim=args.point_dim, batch_first=args.batch_first)

    # draw_scenes へ渡す形式はリポジトリ内の使用例に合わせて points_1 / points_2 を (N,3) で渡す
    try:
        V.draw_scenes(points_1=pc1, points_2=pc2)
    except TypeError:
        # 万が一引数名が異なる場合のフォールバック
        V.draw_scenes(pc1, pc2)


if __name__ == '__main__':
    main()
