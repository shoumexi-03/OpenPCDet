#!/usr/bin/env python3
"""
Compute confusion matrix between GT infos and detection results (12-class).
Usage examples:
  python tools/analysis/confusion_matrix_12class.py --det_pickle /path/to/det_annos.pkl --gt_infos /path/to/custom_infos_val.pkl --out_csv out.csv
  python tools/analysis/confusion_matrix_12class.py --det_txt_dir /path/to/det_txts --gt_infos /path/to/custom_infos_val.pkl
"""
import argparse
import pickle
import numpy as np
import os
import csv
from collections import defaultdict, Counter


def load_infos(pkl_path):
    with open(pkl_path, 'rb') as f:
        infos = pickle.load(f)
    return infos


def load_det_pickle(pkl_path):
    with open(pkl_path, 'rb') as f:
        dets = pickle.load(f)
    return dets


def load_txt_dir(txt_dir):
    dets = []
    for fn in sorted(os.listdir(txt_dir)):
        if not fn.endswith('.txt'):
            continue
        frame_id = os.path.splitext(fn)[0]
        names = []
        locs = []
        with open(os.path.join(txt_dir, fn), 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 1:
                    continue
                name = parts[0]
                # Try to extract x,y,z from KITTI-like txt; fallback zeros
                x = y = z = 0.0
                try:
                    # typical KITTI: name, trunc, occl, alpha, bbox4, h,w,l, x,y,z, ry, score
                    if len(parts) >= 15:
                        x = float(parts[-7])
                        y = float(parts[-6])
                        z = float(parts[-5])
                except Exception:
                    pass
                names.append(name)
                locs.append([x, y, z])
        dets.append({'frame_id': frame_id, 'name': np.array(names), 'location': np.array(locs)})
    return dets


def get_frame_id(info):
    if 'point_cloud' in info and 'lidar_idx' in info['point_cloud']:
        return f"{info['point_cloud']['lidar_idx']:06d}"
    if 'frame_id' in info:
        return str(info['frame_id']).zfill(6)
    if 'token' in info:
        return str(info['token'])
    for k in ['image_idx', 'sample_idx', 'index']:
        if k in info:
            return str(info[k]).zfill(6)
    return None


def extract_gt_annos_from_infos(infos):
    frames = {}
    for idx, info in enumerate(infos):
        fid = get_frame_id(info)
        ann = info.get('annos', {})
        names = ann.get('name', [])
        names = list(names) if isinstance(names, (list, np.ndarray)) else []
        loc = None
        if 'location' in ann:
            loc = np.array(ann['location'])
        elif 'gt_boxes_lidar' in ann:
            loc = np.array(ann['gt_boxes_lidar'])[:, 0:3]
        elif 'boxes_lidar' in ann:
            loc = np.array(ann['boxes_lidar'])[:, 0:3]
        elif 'gt_boxes' in ann:
            loc = np.array(ann['gt_boxes'])[:, 0:3]
        else:
            loc = np.zeros((len(names), 3))
        frames[fid if fid is not None else idx] = {'name': np.array(names), 'location': np.array(loc)}
    return frames


def build_class_list_from_cfg():
    try:
        from pcdet.config import cfg
        cls = getattr(cfg, 'CLASS_NAMES', None)
        if cls:
            return list(cls)
    except Exception:
        pass
    return None


def pairwise_matches(gt_loc, dt_loc, dist_thresh):
    if len(gt_loc) == 0 or len(dt_loc) == 0:
        return []
    gt_loc = np.array(gt_loc)
    dt_loc = np.array(dt_loc)
    dists = np.linalg.norm(gt_loc[:, None, :] - dt_loc[None, :, :], axis=2)
    pairs = []
    G, D = dists.shape
    inds = np.array([(i, j) for i in range(G) for j in range(D)])
    flat = dists.flatten()
    order = np.argsort(flat)
    used_g = set()
    used_d = set()
    matches = []
    for idx in order:
        if flat[idx] > dist_thresh:
            break
        i, j = inds[idx]
        if i in used_g or j in used_d:
            continue
        used_g.add(i); used_d.add(j)
        matches.append((i, j, float(flat[idx])))
    return matches


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--det_pickle', type=str, default=None, help='pickle of det_annos (list of dicts)')
    parser.add_argument('--det_txt_dir', type=str, default=None, help='dir of per-frame txt detections (KITTI format)')
    parser.add_argument('--gt_infos', type=str, required=True, help='pickle of dataset infos (train/val)')
    parser.add_argument('--dist_thresh', type=float, default=2.0, help='matching distance threshold (m)')
    parser.add_argument('--out_csv', type=str, default='confusion_matrix.csv')
    args = parser.parse_args()

    infos = load_infos(args.gt_infos)
    gt_frames = extract_gt_annos_from_infos(infos)

    if args.det_pickle:
        dets = load_det_pickle(args.det_pickle)
        det_frames = {}
        for d in dets:
            fid = d.get('frame_id', None)
            if fid is None:
                fid = d.get('image_idx', None)
            if fid is None:
                continue
            det_frames[str(fid).zfill(6)] = {'name': np.array(d.get('name', [])),
                                            'location': np.array(d.get('location', np.zeros((len(d.get('name', [])), 3))))}
    elif args.det_txt_dir:
        det_list = load_txt_dir(args.det_txt_dir)
        det_frames = {}
        for d in det_list:
            det_frames[str(d['frame_id']).zfill(6)] = {'name': np.array(d['name']), 'location': np.array(d['location'])}
    else:
        print("Provide --det_pickle or --det_txt_dir")
        return

    cls_from_cfg = build_class_list_from_cfg()
    if cls_from_cfg is None:
        all_names = set()
        for v in list(gt_frames.values()) + list(det_frames.values()):
            all_names.update([str(x) for x in v['name']])
        class_names = sorted(list(all_names))
    else:
        class_names = list(cls_from_cfg)

    name_to_idx = {n: i for i, n in enumerate(class_names)}
    C = len(class_names)
    conf = np.zeros((C, C), dtype=int)
    gt_counts = Counter()
    dt_counts = Counter()
    matched_pairs = 0

    for fid, gt in gt_frames.items():
        gt_names = [str(x) for x in gt['name']]
        gt_loc = np.array(gt['location']) if gt['location'] is not None else np.zeros((len(gt_names), 3))
        dt = det_frames.get(fid, {'name': np.array([]), 'location': np.zeros((0, 3))})
        dt_names = [str(x) for x in dt['name']]
        dt_loc = np.array(dt['location']) if dt['location'] is not None else np.zeros((len(dt_names), 3))

        for n in gt_names:
            gt_counts[n] += 1
        for n in dt_names:
            dt_counts[n] += 1

        matches = pairwise_matches(gt_loc, dt_loc, args.dist_thresh)
        for gi, di, dist in matches:
            gname = gt_names[gi]
            dname = dt_names[di]
            gi_idx = name_to_idx.get(gname, None)
            di_idx = name_to_idx.get(dname, None)
            if gi_idx is None or di_idx is None:
                continue
            conf[gi_idx, di_idx] += 1
            matched_pairs += 1

    print("Class names (len={})".format(len(class_names)))
    for i, n in enumerate(class_names):
        print(f"{i}: {n}")
    print("\nConfusion matrix (rows=GT, cols=Pred):")
    header = ",".join(["GT\\Pred"] + class_names)
    print(header)
    for i, gn in enumerate(class_names):
        row = [str(conf[i, j]) for j in range(C)]
        print(",".join([gn] + row))

    print("\nGT counts:")
    for n, c in gt_counts.items():
        print(f"  {n}: {c}")
    print("\nDT counts:")
    for n, c in dt_counts.items():
        print(f"  {n}: {c}")

    with open(args.out_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(["GT\\Pred"] + class_names)
        for i, gn in enumerate(class_names):
            w.writerow([gn] + [int(conf[i, j]) for j in range(C)])
    print(f"\nSaved confusion matrix to {args.out_csv}")


if __name__ == '__main__':
    main()
