#!/usr/bin/env python3
"""
pc_bin_info.py

点群の .bin ファイルの情報を表示する簡易スクリプト。
要件:
 - 点群の bin ファイルのパスを引数とする
 - 点群ファイルの shape (および点の数) を出力
 - 点群ファイルの値のタイプ(候補)も出力

使い方:
  python pc_bin_info.py /path/to/pointcloud.bin

出力は日本語で簡潔に表示します。ファイルが曖昧な場合は可能性のある dtype/point_dim の候補を列挙します。
"""

import argparse
import os
import sys
import numpy as np

DTYPE_CANDIDATES = [
    (np.float32, 'float32'),
    (np.float64, 'float64'),
    (np.int32, 'int32'),
    (np.int16, 'int16'),
    (np.uint16, 'uint16'),
    (np.uint8, 'uint8'),
    (np.int8, 'int8'),
]

# 点の次元候補（よく使われるものを優先）
POINT_DIMS = [4, 3, 5, 6, 7, 8]


def find_candidates(file_size: int):
    """ファイルサイズから dtype と point_dim の候補を返す。"""
    candidates = []
    for dtype, name in DTYPE_CANDIDATES:
        itemsize = dtype().itemsize
        for dim in POINT_DIMS:
            if file_size % (itemsize * dim) == 0:
                num_points = file_size // (itemsize * dim)
                candidates.append({
                    'dtype': dtype,
                    'dtype_name': name,
                    'point_dim': dim,
                    'num_points': int(num_points),
                    'itemsize': itemsize,
                })
    return candidates


def choose_best_candidate(candidates):
    """候補の中から優先度ルールで1つ選ぶ。

    優先度:
      1) float を優先
      2) point_dim は 4 > 3 > others
      3) 小さい itemsize を優先 (省メモリの可能性が高い)
    """
    if not candidates:
        return None

    def score(c):
        score = 0
        # float 系にボーナス
        if np.issubdtype(c['dtype'], np.floating):
            score += 100
        # point dim の優先順位
        if c['point_dim'] == 4:
            score += 50
        elif c['point_dim'] == 3:
            score += 40
        else:
            score += max(0, 30 - c['point_dim'])
        # 小さい itemsize を好む
        score += int(10 - c['itemsize'])
        return score

    best = max(candidates, key=score)
    return best


def print_candidates(candidates):
    if not candidates:
        print("候補なし: ファイルサイズから dtype/点次元を推定できませんでした。")
        return
    print("推定候補:")
    for c in candidates:
        print(f" - dtype={c['dtype_name']}, point_dim={c['point_dim']}, num_points={c['num_points']}")


def sample_points(file_path, candidate, max_samples=5):
    dtype = candidate['dtype']
    dim = candidate['point_dim']
    num_points = candidate['num_points']
    # 最初の few サンプルだけ読み込む
    sample_count = min(max_samples, num_points)
    count = sample_count * dim
    try:
        with open(file_path, 'rb') as f:
            # numpy.fromfile はファイルオブジェクトを直接受け取れないので、np.fromfile を使う代わりに np.frombuffer を使う
            data = f.read(count * candidate['itemsize'])
            arr = np.frombuffer(data, dtype=dtype)
            if arr.size % dim != 0:
                # 読み取りが不完全な場合は空を返す
                return None
            arr = arr.reshape(-1, dim)
            return arr
    except Exception:
        return None


def process_file(file_path, dtype=np.float32, point_dim=4, zero_norm_thresh=1e-6):
    """ファイルを解析して統計を返す。"""
    itemsize = dtype().itemsize
    file_size = os.path.getsize(file_path)
    num_points = file_size // (itemsize * point_dim)

    # 最低限のチェック
    if num_points == 0:
        return {
            'file': os.path.basename(file_path),
            'num_points': 0,
            'valid_count': 0,
            'compacted_bytes': 0,
            'valid_ratio': 0.0,
            'file_size': file_size,
            'ok': False,
            'sample_points': [],
        }

    # 読み込み（不完全な末尾があっても切り捨てる）
    raw = np.fromfile(file_path, dtype=dtype)
    available_points = raw.size // point_dim
    if available_points == 0:
        return {
            'file': os.path.basename(file_path),
            'num_points': 0,
            'valid_count': 0,
            'compacted_bytes': 0,
            'valid_ratio': 0.0,
            'file_size': file_size,
            'ok': False,
            'sample_points': [],
        }
    if available_points < num_points:
        num_points = available_points

    arr = raw[:num_points * point_dim].reshape(num_points, point_dim)

    coords = arr[:, :3]
    finite_mask = np.isfinite(coords).all(axis=1)
    norm = np.linalg.norm(coords, axis=1)
    valid_mask = finite_mask & (norm > zero_norm_thresh)
    valid_count = int(valid_mask.sum())

    # 有効点から最大5点をサンプリングして返す
    sample_points_list = []
    if valid_count > 0:
        valid_points = arr[valid_mask]
        sample = valid_points[:5]
        # list にして JSON 風に扱いやすくする
        sample_points_list = [ [float(x) for x in p] for p in sample ]

    compacted_bytes = valid_count * point_dim * itemsize
    valid_ratio = (valid_count / num_points) if num_points > 0 else 0.0

    return {
        'file': os.path.basename(file_path),
        'num_points': int(num_points),
        'valid_count': valid_count,
        'compacted_bytes': int(compacted_bytes),
        'valid_ratio': float(valid_ratio),
        'file_size': file_size,
        'ok': True,
        'sample_points': sample_points_list,
    }


def main():
    parser = argparse.ArgumentParser(description='点群 bin ファイル情報表示 (KITTI 形式を前提)。ファイルまたはディレクトリを指定できます。')
    parser.add_argument('path', help='点群 .bin ファイルまたはディレクトリのパス')
    parser.add_argument('--csv', '-o', help='出力 CSV ファイルのパス (ディレクトリを指定した場合は必須)', default=None)
    parser.add_argument('--recursive', '-r', action='store_true', help='ディレクトリ内を再帰的に検索して .bin を処理する')
    args = parser.parse_args()

    path = args.path
    if not os.path.exists(path):
        print(f"エラー: パスが見つかりません: {path}")
        sys.exit(2)

    dtype = np.float32
    point_dim = 4
    itemsize = dtype().itemsize

    # ファイルなら従来の単体処理（出力は画面、CSVはオプション）
    if os.path.isfile(path):
        info = process_file(path, dtype=dtype, point_dim=point_dim)
        print(f"ファイル: {path}")
        print(f"サイズ: {info['file_size']} バイト")
        if not info['ok']:
            print("ファイルの解析に失敗しました（サイズ不整合など）。")
            sys.exit(1)

        print(f"推定: dtype=float32, point_dim=4 (KITTI), num_points={info['num_points']}")
        print(f"実際に存在する点の数: {info['valid_count']} / {info['num_points']} (比率: {info['valid_ratio']:.4f})")
        print(f"有効点のみで構成した場合のバイト数: {info['compacted_bytes']} バイト")

        # 有効点のサンプル表示（最大5点）
        samples = info.get('sample_points', [])
        if samples:
            print("サンプル点（最大5）:")
            for s in samples:
                print(f"  {s}")

        # CSV 出力が指定されていれば書き出す
        if args.csv:
            import csv
            with open(args.csv, 'w', newline='') as cf:
                writer = csv.writer(cf)
                writer.writerow(['file', 'valid_count', 'compacted_bytes', 'valid_ratio'])
                writer.writerow([info['file'], info['valid_count'], info['compacted_bytes'], f"{info['valid_ratio']:.6f}"])
            print(f"CSV に書き出しました: {args.csv}")

        return

    # ディレクトリ処理
    if os.path.isdir(path):
        if args.csv is None:
            print("エラー: ディレクトリ処理時は --csv に出力先を指定してください。")
            sys.exit(2)

        # .bin ファイル一覧取得
        bin_files = []
        if args.recursive:
            for root, _, files in os.walk(path):
                for f in files:
                    if f.lower().endswith('.bin'):
                        bin_files.append(os.path.join(root, f))
        else:
            for f in os.listdir(path):
                if f.lower().endswith('.bin'):
                    bin_files.append(os.path.join(path, f))

        if not bin_files:
            print("指定ディレクトリに .bin ファイルが見つかりませんでした。")
            sys.exit(1)

        results = []
        for bf in sorted(bin_files):
            info = process_file(bf, dtype=dtype, point_dim=point_dim)
            results.append(info)
            print(f"{info['file']}: valid={info['valid_count']} / {info.get('num_points',0)} (ratio={info['valid_ratio']:.4f})")

        # CSV に書き出し
        import csv
        with open(args.csv, 'w', newline='') as cf:
            writer = csv.writer(cf)
            writer.writerow(['file', 'valid_count', 'compacted_bytes', 'valid_ratio'])
            for info in results:
                writer.writerow([info['file'], info['valid_count'], info['compacted_bytes'], f"{info['valid_ratio']:.6f}"])

        print(f"完了: {len(results)} ファイルの結果を CSV に書き出しました: {args.csv}")
        return


if __name__ == '__main__':
    main()
