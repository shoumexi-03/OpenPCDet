#!/usr/bin/env python3
"""
Generate ImageSets/train.txt and ImageSets/test.txt

Counts .txt files in `training/label` and `testing/label` under a data directory
and writes zero-padded 6-digit ids from 000000 up to count-1 (one per line)
into `ImageSets/train.txt` and `ImageSets/test.txt`.

Usage:
  python3 tools/scripts/generate_imagesets.py --data_dir data/custom

"""
import argparse
from pathlib import Path


def count_txt_files(d: Path) -> int:
    if not d.exists() or not d.is_dir():
        return 0
    return sum(1 for p in d.iterdir() if p.is_file() and p.suffix == '.txt')


def write_list(path: Path, count: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for i in range(count):
            f.write(f"{i:06d}\n")


def main():
    parser = argparse.ArgumentParser(description='Generate ImageSets files from label folders')
    parser.add_argument('--data_dir', type=str, default='data/custom', help='Base data directory (contains ImageSets/, training/, testing/)')
    parser.add_argument('--pad', type=int, default=6, help='Zero-pad width for ids (default: 6)')
    parser.add_argument('--only_if_missing', action='store_true', help='Do not overwrite existing train.txt/test.txt')
    args = parser.parse_args()

    base = Path(args.data_dir)
    train_label = base / 'training' / 'label'
    test_label = base / 'testing' / 'label'
    imagesets_dir = base / 'ImageSets'
    train_txt = imagesets_dir / 'train.txt'
    test_txt = imagesets_dir / 'test.txt'

    train_count = count_txt_files(train_label)
    test_count = count_txt_files(test_label)

    if args.only_if_missing and train_txt.exists():
        print(f"Skipping existing: {train_txt}")
    else:
        write_list(train_txt, train_count)
        print(f"Wrote {train_txt} ({train_count} lines)")

    if args.only_if_missing and test_txt.exists():
        print(f"Skipping existing: {test_txt}")
    else:
        write_list(test_txt, test_count)
        print(f"Wrote {test_txt} ({test_count} lines)")

    print('Summary:')
    print(f'  training/label: {train_label} -> {train_count} files')
    print(f'  testing/label:  {test_label} -> {test_count} files')


if __name__ == '__main__':
    main()
