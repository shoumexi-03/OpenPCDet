#!/usr/bin/env python3
"""
Compute mean/median/std of object sizes (anchors) per class from KITTI-style label files.

Usage:
  python tools/scripts/compute_anchor_stats.py --label_dir /path/to/label_dir \
      [--output stats.json] [--map_json mapping.json]

- label_dir: directory containing KITTI-style .txt label files
- map_json: optional JSON file mapping original class names to target class names
- output: path to write JSON summary (defaults to <label_dir>/anchor_stats.json)

The script expects KITTI label format where fields are:
  type, truncation, occlusion, alpha, bbox(4), h, w, l, x, y, z, rotation_y
It will extract (l, w, h) as anchor size per object and aggregate per (mapped) class.
"""

import argparse
import glob
import json
import os
import sys
from collections import defaultdict

try:
    import numpy as np
except Exception:
    print('numpy is required. Install with: pip install numpy', file=sys.stderr)
    raise


def parse_kitti_line(line):
    # split, ignore extra spaces
    toks = line.strip().split()
    if len(toks) < 11:
        return None
    cls = toks[0]
    # Standard KITTI: toks[8]=height,9=width,10=length
    try:
        h = float(toks[8])
        w = float(toks[9])
        l = float(toks[10])
    except Exception:
        # try to be tolerant: search for three consecutive floats after bbox
        floats = []
        for t in toks[4:]:
            try:
                floats.append(float(t))
            except Exception:
                pass
        if len(floats) >= 7:
            # bbox 4 + h,w,l + x,y,z -> h,w,l at positions 4,5,6
            h, w, l = floats[4], floats[5], floats[6]
        elif len(floats) >= 3:
            # fallback
            h, w, l = floats[0], floats[1], floats[2]
        else:
            return None

    return cls, (l, w, h)


def load_mapping(map_json_path):
    if not map_json_path:
        return None
    with open(map_json_path, 'r') as f:
        m = json.load(f)
    # ensure keys/values are strings
    return {str(k): str(v) for k, v in m.items()}


def compute_stats(sizes_list):
    arr = np.array(sizes_list, dtype=float)
    mean = arr.mean(axis=0).tolist()
    median = np.median(arr, axis=0).tolist()
    std = arr.std(axis=0).tolist()
    return {
        'count': int(arr.shape[0]),
        'mean_lwh': [float(x) for x in mean],
        'median_lwh': [float(x) for x in median],
        'std_lwh': [float(x) for x in std]
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--label_dir', required=True, help='Directory containing KITTI-style .txt label files')
    parser.add_argument('--output', default=None, help='Output JSON path (default: <label_dir>/anchor_stats.json)')
    parser.add_argument('--map_json', default=None, help='Optional JSON mapping original class -> target class')
    parser.add_argument('--pattern', default='*.txt', help='Filename glob pattern for label files (default: *.txt)')
    parser.add_argument('--ignore_classes', default='', help='Comma-separated class names to ignore (e.g. DontCare)')
    args = parser.parse_args()

    label_dir = os.path.abspath(args.label_dir)
    if not os.path.isdir(label_dir):
        print(f'Label directory does not exist: {label_dir}', file=sys.stderr)
        sys.exit(2)

    map_dict = load_mapping(args.map_json)
    ignore_set = set([c.strip() for c in args.ignore_classes.split(',') if c.strip()])

    sizes_by_class = defaultdict(list)
    files = sorted(glob.glob(os.path.join(label_dir, args.pattern)))
    if len(files) == 0:
        print(f'No label files found in {label_dir} matching pattern {args.pattern}', file=sys.stderr)
        sys.exit(1)

    processed = 0
    for fpath in files:
        try:
            with open(fpath, 'r') as f:
                for line in f:
                    if not line.strip():
                        continue
                    parsed = parse_kitti_line(line)
                    if parsed is None:
                        continue
                    cls, lwh = parsed
                    if cls in ignore_set:
                        continue
                    if map_dict is not None and cls in map_dict:
                        cls_m = map_dict[cls]
                    else:
                        cls_m = cls
                    sizes_by_class[cls_m].append(lwh)
                    processed += 1
        except Exception as e:
            print(f'Warning: failed to parse {fpath}: {e}', file=sys.stderr)

    if processed == 0:
        print('No objects processed from label files.', file=sys.stderr)
        sys.exit(1)

    summary = {}
    for cls, sizes in sizes_by_class.items():
        summary[cls] = compute_stats(sizes)

    out_path = args.output if args.output else os.path.join(label_dir, 'anchor_stats.json')
    with open(out_path, 'w') as of:
        json.dump(summary, of, indent=2)

    # print concise table
    print('\nAnchor stats written to:', out_path)
    print('Processed files: %d, objects: %d' % (len(files), processed))
    print('\nPer-class summary (count, mean_l,w,h):')
    for cls, v in summary.items():
        mean = v['mean_lwh']
        print(f" - {cls}: {v['count']}, mean_lwh={mean}")


if __name__ == '__main__':
    main()
