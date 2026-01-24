"""
変換スクリプト: points_2 用の .bin ファイル群を一括で読み、座標変換を適用して新しい .bin ファイルを出力します。

想定フォーマット:
 - float32 の連続データを np.fromfile で読み込み、点ごとに point_dim 個の float を持つ行列に reshape します。
 - デフォルトは point_dim=4 (batch_id, x, y, z) を想定。
 - batch_id が先頭にある場合は --batch_first を指定（デフォルト True）。
 - 変換行列は 4x4 の同次変換行列を指定可能（--transform_file）。指定しない場合はデフォルトの行列を使用します。

usage example:
 python tools/scripts/convert_points2_transform.py \
    --input_dir /path/to/points2_dir \
    --output_dir /path/to/out_dir \
    --point_dim 5 \
    --batch_first \
    --transform_file /path/to/transform.txt

出力ファイルは入力ファイルと同名で output_dir に保存されます。
"""

import argparse
from pathlib import Path
import numpy as np

DEFAULT_TRANSFORM = np.array([
    [-7.76033938e-01,  6.30395445e-01,  1.62980686e-02,  3.70604252e+01],
    [-6.28552900e-01, -7.75314141e-01,  6.10074928e-02,  7.68650390e+00],
    [ 5.11275041e-02,  3.71212911e-02,  9.97927931e-01, -6.12326037e-01],
    [ 0.00000000e+00,  0.00000000e+00,  0.00000000e+00,  1.00000000e+00]
], dtype=np.float32)


def load_transform(path: Path):
    arr = np.loadtxt(str(path), dtype=np.float32)
    if arr.size == 16:
        arr = arr.reshape(4,4)
    if arr.shape != (4,4):
        raise ValueError('transform file must contain 16 numbers or a 4x4 matrix')
    return arr


def transform_file(in_path: Path, out_path: Path, transform: np.ndarray, point_dim: int = 4, batch_first: bool = True, overwrite: bool = False):
    if out_path.exists() and not overwrite:
        print(f"skip (exists): {out_path}")
        return

    data = np.fromfile(str(in_path), dtype=np.float32)
    if data.size % point_dim != 0:
        raise ValueError(f"file {in_path} size {data.size} is not divisible by point_dim={point_dim}")
    points = data.reshape(-1, point_dim)

    if batch_first:
        if point_dim < 4:
            raise ValueError('point_dim must be >=4 when batch_first is True')
        batch_ids = points[:, 0:1]
        xyz = points[:, 1:4]
        other = points[:, 4:] if point_dim > 4 else None
    else:
        batch_ids = None
        xyz = points[:, 0:3]
        other = points[:, 3:] if point_dim > 3 else None

    # homogeneous coordinates
    ones = np.ones((xyz.shape[0], 1), dtype=np.float32)
    hom = np.hstack((xyz.astype(np.float32), ones))  # (N,4)
    transformed = (transform @ hom.T).T[:, :3].astype(np.float32)

    if batch_first:
        out_parts = [batch_ids.astype(np.float32), transformed]
    else:
        out_parts = [transformed]
    if other is not None:
        out_parts.append(other.astype(np.float32))

    out_arr = np.hstack(out_parts)
    out_arr.astype(np.float32).tofile(str(out_path))
    print(f"wrote: {out_path} (points: {out_arr.shape[0]}, dim: {out_arr.shape[1]})")


def main():
    parser = argparse.ArgumentParser(description='Convert points_2 bins by applying a 4x4 transform')
    parser.add_argument('--input_dir', type=str, required=True, help='directory with input .bin files for points_2')
    parser.add_argument('--output_dir', type=str, required=True, help='directory to write transformed .bin files')
    parser.add_argument('--transform_file', type=str, default=None, help='text file containing 16 numbers or 4x4 matrix for transform')
    parser.add_argument('--point_dim', type=int, default=4, help='number of floats per point (default 4: batch_id,x,y,z)')
    parser.add_argument('--batch_first', action='store_true', help='treat first float as batch_id (default: False)')
    parser.add_argument('--overwrite', action='store_true', help='overwrite existing output files')
    parser.add_argument('--ext', type=str, default='.bin', help='file extension to process')
    args = parser.parse_args()

    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.transform_file:
        transform = load_transform(Path(args.transform_file))
    else:
        transform = DEFAULT_TRANSFORM

    files = sorted(in_dir.glob(f'*{args.ext}'))
    if not files:
        print('no files found')
        return

    for f in files:
        out_path = out_dir / f.name
        transform_file(f, out_path, transform, point_dim=args.point_dim, batch_first=args.batch_first, overwrite=args.overwrite)


if __name__ == '__main__':
    main()
