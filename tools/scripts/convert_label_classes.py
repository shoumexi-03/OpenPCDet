#!/usr/bin/env python3
"""
Convert class names in KITTI-style label .txt files inside a directory.
Usage examples:
  # provide mapping inline
  python tools/scripts/convert_label_classes.py --input_dir data/custom/training/label --map "Bus:Truck,Van:Truck,TrashCan:Truck,Scooter:Pedestrian" --output_dir data/custom/training/label_converted

  # provide mapping json file
  python tools/scripts/convert_label_classes.py --input_dir data/custom/training/label --map_json mapping.json --output_dir data/custom/training/label_converted

  # use project cfg mapping (if available)
  python tools/scripts/convert_label_classes.py --input_dir data/custom/training/label --use_cfg --output_dir data/custom/training/label_converted

The script writes converted files to output_dir (defaults to input_dir if omitted, in-place replace).
"""
import argparse
import json
import os
from pathlib import Path
from collections import Counter


def load_map_from_inline(s: str):
    m = {}
    if not s:
        return m
    for part in s.split(','):
        if ':' not in part:
            continue
        k,v = part.split(':',1)
        m[k.strip()] = v.strip()
    return m


def load_map_from_json(path: Path):
    with open(path, 'r') as f:
        return json.load(f)


def load_map_from_cfg():
    try:
        from pcdet.config import cfg
        m = getattr(cfg.DATA_CONFIG, 'MAP_CLASS_TO_KITTI', None)
        if isinstance(m, dict):
            return m
    except Exception:
        pass
    return None


def convert_file(in_path: Path, out_path: Path, mapping: dict, unknown_action: str = 'keep'):
    """Convert class names for single file. unknown_action: 'keep'|'drop'|'error' """
    lines = in_path.read_text(encoding='utf-8').splitlines()
    out_lines = []
    kept = 0
    dropped = 0
    unmapped = 0
    for ln in lines:
        if not ln.strip():
            continue
        parts = ln.split()
        orig = parts[0]
        if orig in mapping:
            parts[0] = mapping[orig]
            out_lines.append(' '.join(parts))
            kept += 1
        else:
            unmapped += 1
            if unknown_action == 'keep':
                out_lines.append(' '.join(parts))
                kept += 1
            elif unknown_action == 'drop':
                dropped += 1
                continue
            else:
                raise RuntimeError(f"Unknown class '{orig}' in {in_path}")
    out_path.write_text('\n'.join(out_lines) + ('\n' if out_lines else ''), encoding='utf-8')
    return {'kept': kept, 'dropped': dropped, 'unmapped': unmapped, 'in': len(lines), 'out': len(out_lines)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_dir', required=True, type=str)
    parser.add_argument('--output_dir', required=False, type=str, default=None)
    parser.add_argument('--map', required=False, type=str, default='')
    parser.add_argument('--map_json', required=False, type=str, default=None)
    parser.add_argument('--use_cfg', action='store_true', help='Load MAP_CLASS_TO_KITTI from pcdet.config.cfg if available')
    parser.add_argument('--unknown_action', choices=['keep','drop','error'], default='keep')
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    if not input_dir.exists() or not input_dir.is_dir():
        raise SystemExit(f"input_dir not found: {input_dir}")

    out_dir = Path(args.output_dir) if args.output_dir is not None else input_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    mapping = {}
    if args.use_cfg:
        m = load_map_from_cfg()
        if m is None:
            print("Warning: cfg.DATA_CONFIG.MAP_CLASS_TO_KITTI not found or invalid")
        else:
            mapping.update(m)
    if args.map_json:
        mapping.update(load_map_from_json(Path(args.map_json)))
    if args.map:
        mapping.update(load_map_from_inline(args.map))

    if not mapping:
        raise SystemExit('No mapping provided. Use --map, --map_json or --use_cfg')

    stats = Counter()
    per_file_stats = {}
    class_counter_before = Counter()
    class_counter_after = Counter()

    txts = sorted([p for p in input_dir.iterdir() if p.is_file() and p.suffix == '.txt'])
    for p in txts:
        rel = p.name
        out_p = out_dir / rel
        r = convert_file(p, out_p, mapping, unknown_action=args.unknown_action)
        per_file_stats[rel] = r
        stats.update({'in': r['in'], 'out': r['out'], 'kept': r['kept'], 'dropped': r['dropped'], 'unmapped': r['unmapped']})
        # accumulate class counts
        for ln in p.read_text(encoding='utf-8').splitlines():
            if not ln.strip():
                continue
            class_counter_before[ln.split()[0]] += 1
        for ln in out_p.read_text(encoding='utf-8').splitlines():
            if not ln.strip():
                continue
            class_counter_after[ln.split()[0]] += 1

    print('Processed files:', len(txts))
    print('Totals:', dict(stats))
    print('\nClass counts before:')
    for k,v in class_counter_before.most_common():
        print(f'  {k}: {v}')
    print('\nClass counts after:')
    for k,v in class_counter_after.most_common():
        print(f'  {k}: {v}')

    summary_path = out_dir / 'convert_mapping_summary.json'
    with open(summary_path, 'w') as f:
        json.dump({'mapping': mapping, 'totals': dict(stats), 'class_before': dict(class_counter_before), 'class_after': dict(class_counter_after)}, f, indent=2)
    print('\nWrote summary to', summary_path)

if __name__ == '__main__':
    main()
