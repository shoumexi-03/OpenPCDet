#!/usr/bin/env python3
"""
2つの点群ディレクトリを対応ファイルごとに結合して出力ディレクトリへ保存するスクリプト
- 引数:
  --dir1: 1つ目の入力ディレクトリ（例: /path/to/points1）
  --dir2: 2つ目の入力ディレクトリ（例: /path/to/points2）
  --out_dir: 出力ディレクトリ（作成される）
  --point_dim: 1 点あたりの float 数（デフォルト 4）
  --ext: 処理対象ファイル拡張子（デフォルト .bin）
  --overwrite: 既存出力ファイルを上書きするフラグ

- 動作:
  両ディレクトリに共通するファイル名を取得し、対応するファイルごとに読み込んで縦方向に結合（np.vstack）し、同名で out_dir に出力します。
  ファイルが片方にしかない場合は警告表示してスキップします。

注意: 入出力は float32 の連続配列（.bin）または .npy（np.save）を想定しています。
"""

import argparse
from pathlib import Path
import numpy as np
import sys


def read_points_bin(path: Path, point_dim: int):
    raw = np.fromfile(str(path), dtype=np.float32)
    if raw.size == 0:
        return np.zeros((0, point_dim), dtype=np.float32)
    if raw.size % point_dim != 0:
        raise ValueError(f"file size {raw.size} is not divisible by point_dim={point_dim}: {path}")
    return raw.reshape(-1, point_dim)


def read_points(path: Path, point_dim: int):
    if not path.exists():
        raise FileNotFoundError(f"file not found: {path}")
    if path.suffix == '.npy':
        arr = np.load(str(path))
        arr = arr.astype(np.float32)
        if arr.ndim != 2:
            raise ValueError(f"unexpected npy point array shape: {arr.shape} in {path}")
        return arr
    else:
        return read_points_bin(path, point_dim)


def write_points_bin(path: Path, arr: np.ndarray, overwrite: bool = False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        print(f"skip exists: {path}")
        return
    arr.astype(np.float32).tofile(str(path))


def main():
    parser = argparse.ArgumentParser(description='Merge two pointcloud directories file-by-file')
    parser.add_argument('--dir1', required=True, help='first input directory')
    parser.add_argument('--dir2', required=True, help='second input directory')
    parser.add_argument('--out_dir', required=True, help='output directory')
    parser.add_argument('--point_dim', type=int, default=4, help='number of floats per point (default:4)')
    parser.add_argument('--ext', type=str, default='.bin', help='file extension to process (default: .bin)')
    parser.add_argument('--overwrite', action='store_true', help='overwrite existing output files')
    args = parser.parse_args()

    dir1 = Path(args.dir1)
    dir2 = Path(args.dir2)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not dir1.is_dir():
        print(f"dir1 is not a directory: {dir1}")
        sys.exit(2)
    if not dir2.is_dir():
        print(f"dir2 is not a directory: {dir2}")
        sys.exit(2)

    files1 = {p.name for p in dir1.glob(f'*{args.ext}')}
    files2 = {p.name for p in dir2.glob(f'*{args.ext}')}

    common = sorted(list(files1 & files2))
    only1 = sorted(list(files1 - files2))
    only2 = sorted(list(files2 - files1))

    if only1:
        print(f"Warning: files present only in dir1 (skipped): {len(only1)}")
    if only2:
        print(f"Warning: files present only in dir2 (skipped): {len(only2)}")

    if not common:
        print("No common files to merge. Exiting.")
        return

    for name in common:
        p1 = dir1 / name
        p2 = dir2 / name
        outp = out_dir / name
        try:
            pts1 = read_points(p1, args.point_dim)
            pts2 = read_points(p2, args.point_dim)
        except Exception as e:
            print(f"Error reading {name}: {e}")
            continue

        # 縦方向に結合
        try:
            merged = np.vstack((pts1, pts2)) if pts1.size and pts2.size else (pts1 if pts2.size==0 else pts2)
        except Exception as e:
            print(f"Error stacking {name}: {e}")
            continue

        try:
            write_points_bin(outp, merged, overwrite=args.overwrite)
        except Exception as e:
            print(f"Error writing {outp}: {e}")
            continue

        print(f"merged: {name} -> {outp} (pts: {merged.shape[0]}, dim: {merged.shape[1]})")


if __name__ == '__main__':
    main()
