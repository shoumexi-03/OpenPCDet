import time

import numpy as np
import torch
import tqdm
import csv, os

from pcdet.models import load_data_to_gpu
from pcdet.utils import common_utils


def statistics_info(cfg, ret_dict, metric, disp_dict):
    for cur_thresh in cfg.MODEL.POST_PROCESSING.RECALL_THRESH_LIST:
        metric['recall_roi_%s' % str(cur_thresh)] += ret_dict.get('roi_%s' % str(cur_thresh), 0)
        metric['recall_rcnn_%s' % str(cur_thresh)] += ret_dict.get('rcnn_%s' % str(cur_thresh), 0)
    metric['gt_num'] += ret_dict.get('gt', 0)
    min_thresh = cfg.MODEL.POST_PROCESSING.RECALL_THRESH_LIST[0]
    disp_dict['recall_%s' % str(min_thresh)] = \
        '(%d, %d) / %d' % (metric['recall_roi_%s' % str(min_thresh)], metric['recall_rcnn_%s' % str(min_thresh)], metric['gt_num'])


def eval_one_epoch(cfg, args, model, dataloader, epoch_id, logger, dist_test=False, result_dir=None):
    result_dir.mkdir(parents=True, exist_ok=True)

    # Create a unified eval output directory under the model config folder:
    # Find 'eval' ancestor and set model_dir = eval.parent.parent (e.g. .../voxel_rcnn_2inputs_max_int8)
    from datetime import datetime
    timestamp = datetime.now().strftime('%Y%m%d%H%M')  # 12-digit timestamp

    # Use the provided result_dir as the final output directory (do not auto-create yaml-level eval dirs).
    final_output_dir = result_dir
    # ensure timestamped parent exists if result_dir points at a timestamp dir created upstream
    final_output_dir.mkdir(parents=True, exist_ok=True)

    # ensure output path exists
    if args.save_to_file:
        final_output_dir.mkdir(parents=True, exist_ok=True)

    # Reconfigure logger file handlers to write into the new final_output_dir
    try:
        import logging, os
        # collect existing file handler basenames
        basenames = []
        for h in list(logger.handlers):
            if isinstance(h, logging.FileHandler):
                try:
                    base = getattr(h, 'baseFilename', None)
                    if base:
                        basenames.append(os.path.basename(base))
                except Exception:
                    pass
                try:
                    h.flush()
                    h.close()
                except Exception:
                    pass
                try:
                    logger.removeHandler(h)
                except Exception:
                    pass
        # choose filename
        if len(basenames) > 0 and basenames[0]:
            new_log_name = basenames[0]
        else:
            new_log_name = f"eval_{timestamp}.log"
        new_log_path = final_output_dir / new_log_name
        # add new file handler
        fh = logging.FileHandler(filename=str(new_log_path))
        fh.setLevel(logging.INFO)
        formatter = logging.Formatter('%(asctime)s  %(levelname)5s  %(message)s')
        fh.setFormatter(formatter)
        logger.addHandler(fh)
    except Exception:
        # if logger reconfiguration fails, continue without failing evaluation
        pass

    # --- Ensure we use the single metrics CSV at the timestamp directory root ---
    try:
        # prefer an existing file created by the caller: cfg.TAG_<timestamp>.csv
        candidates = list(final_output_dir.glob(f"{cfg.TAG}_*.csv")) if final_output_dir is not None else []
        if len(candidates) > 0:
            # pick most recently modified candidate
            metrics_file = max(candidates, key=lambda p: p.stat().st_mtime)
        else:
            # create the canonical metrics file named [yamlname]_[timestamp].csv
            metrics_file = final_output_dir / f"{cfg.TAG}_{timestamp}.csv"
            try:
                import csv as _csv
                with open(metrics_file, 'w', newline='') as f:
                    writer = _csv.DictWriter(f, fieldnames=['epoch', 'split'])
                    writer.writeheader()
                logger.info('Created metrics CSV: %s' % str(metrics_file))
            except Exception:
                # non-fatal: allow later writes to create or extend the file
                pass
    except Exception:
        # fallback
        metrics_file = final_output_dir / f"{cfg.TAG}_{timestamp}.csv"

    metric = {
        'gt_num': 0,
    }
    for cur_thresh in cfg.MODEL.POST_PROCESSING.RECALL_THRESH_LIST:
        metric['recall_roi_%s' % str(cur_thresh)] = 0
        metric['recall_rcnn_%s' % str(cur_thresh)] = 0

    dataset = dataloader.dataset
    class_names = dataset.class_names
    det_annos = []

    if getattr(args, 'infer_time', False):
        start_iter = int(len(dataloader) * 0.1)
        infer_time_meter = common_utils.AverageMeter()

    logger.info('*************** EPOCH %s EVALUATION *****************' % epoch_id)
    if dist_test:
        num_gpus = torch.cuda.device_count()
        local_rank = cfg.LOCAL_RANK % num_gpus
        model = torch.nn.parallel.DistributedDataParallel(
                model,
                device_ids=[local_rank],
                broadcast_buffers=False
        )
    model.eval()
    
    # Small dataset workaround: BN stats may not converge perfectly, so force train mode for BN layers
    for m in model.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.train()

    if cfg.LOCAL_RANK == 0:
        progress_bar = tqdm.tqdm(total=len(dataloader), leave=True, desc='eval', dynamic_ncols=True)
    start_time = time.time()
    for i, batch_dict in enumerate(dataloader):
        # iを表示（デバッグ出力をコメントアウト）
        # print("i:", i)
        load_data_to_gpu(batch_dict)

        if getattr(args, 'infer_time', False):
            start_time = time.time()

        with torch.no_grad():
            pred_dicts, ret_dict = model(batch_dict)

        # デバッグ出力: バッチ内の frame_id と pred_dicts の要素数・score の形状を表示
        # -> 評価時の冗長出力はコメントアウト
        try:
            # print("DEBUG: batch frame_ids=", batch_dict.get('frame_id', None))
            # print("DEBUG: pred_dicts_len=", len(pred_dicts))
            # for j, pd in enumerate(pred_dicts):
            #     scores = pd.get('pred_scores', None)
            #     try:
            #         num_boxes = 0 if scores is None else (scores.shape[0] if hasattr(scores, 'shape') else len(scores))
            #     except Exception:
            #         num_boxes = 'unknown'
            #     keys = list(pd.keys()) if isinstance(pd, dict) else None
            #     print(f"DEBUG: pred[{j}] num_boxes={num_boxes}, keys={keys}")
            pass
        except Exception:
            # suppressed debug print
            pass

        disp_dict = {}

        if getattr(args, 'infer_time', False):
            inference_time = time.time() - start_time
            infer_time_meter.update(inference_time * 1000)
            # use ms to measure inference time
            disp_dict['infer_time'] = f'{infer_time_meter.val:.2f}({infer_time_meter.avg:.2f})'

        statistics_info(cfg, ret_dict, metric, disp_dict)
        annos = dataset.generate_prediction_dicts(
            batch_dict, pred_dicts, class_names,
            output_path=final_output_dir if args.save_to_file else None
        )
        det_annos += annos
        if cfg.LOCAL_RANK == 0:
            progress_bar.set_postfix(disp_dict)
            progress_bar.update()

    if cfg.LOCAL_RANK == 0:
        progress_bar.close()

    if dist_test:
        rank, world_size = common_utils.get_dist_info()
        det_annos = common_utils.merge_results_dist(det_annos, len(dataset), tmpdir=final_output_dir / 'tmpdir')
        metric = common_utils.merge_results_dist([metric], world_size, tmpdir=final_output_dir / 'tmpdir')

    logger.info('*************** Performance of EPOCH %s *****************' % epoch_id)
    sec_per_example = (time.time() - start_time) / len(dataloader.dataset)
    logger.info('Generate label finished(sec_per_example: %.4f second).' % sec_per_example)

    if cfg.LOCAL_RANK != 0:
        return {}

    ret_dict = {}
    if dist_test:
        for key, val in metric[0].items():
            for k in range(1, world_size):
                metric[0][key] += metric[k][key]
        metric = metric[0]

    gt_num_cnt = metric['gt_num']
    for cur_thresh in cfg.MODEL.POST_PROCESSING.RECALL_THRESH_LIST:
        cur_roi_recall = metric['recall_roi_%s' % str(cur_thresh)] / max(gt_num_cnt, 1)
        cur_rcnn_recall = metric['recall_rcnn_%s' % str(cur_thresh)] / max(gt_num_cnt, 1)
        logger.info('recall_roi_%s: %f' % (cur_thresh, cur_roi_recall))
        logger.info('recall_rcnn_%s: %f' % (cur_thresh, cur_rcnn_recall))
        ret_dict['recall/roi_%s' % str(cur_thresh)] = cur_roi_recall
        ret_dict['recall/rcnn_%s' % str(cur_thresh)] = cur_rcnn_recall

    total_pred_objects = 0
    for anno in det_annos:
        total_pred_objects += anno['name'].__len__()
    logger.info('Average predicted number of objects(%d samples): %.3f'
                % (len(det_annos), total_pred_objects / max(1, len(det_annos))))

    # --- 追加: 混同行列（デバッグ）を出力 ---
    try:
        def _to_int_id(fid):
            try:
                return int(str(fid))
            except Exception:
                try:
                    return int(str(fid).lstrip('0'))
                except Exception:
                    return None

        # build GT frames dict from dataset infos
        gt_frames = {}
        if hasattr(dataset, 'custom_infos'):
            for info in dataset.custom_infos:
                try:
                    lid = info.get('point_cloud', {}).get('lidar_idx', None)
                    if lid is None:
                        continue
                    fid = int(lid)
                    ann = info.get('annos', {})
                    # prefer gt_boxes_lidar centers if available
                    if 'gt_boxes_lidar' in ann:
                        loc = np.array(ann['gt_boxes_lidar'])[:, 0:3]
                    elif 'location' in ann:
                        loc = np.array(ann['location'])
                    else:
                        loc = np.zeros((len(ann.get('name', [])), 3))
                    names = [str(x) for x in ann.get('name', [])]
                    gt_frames[fid] = {'name': np.array(names), 'location': np.array(loc)}
                except Exception:
                    continue

        # build det frames dict from det_annos
        det_frames = {}
        for d in det_annos:
            try:
                fid_raw = d.get('frame_id', None)
                if fid_raw is None:
                    continue
                # frame_id may be '000001' or int
                try:
                    fid = int(str(fid_raw))
                except Exception:
                    try:
                        fid = int(str(fid_raw).lstrip('0'))
                    except Exception:
                        continue
                names = [str(x) for x in d.get('name', [])]
                loc = None
                if 'location' in d and d.get('location') is not None:
                    loc = np.array(d.get('location'))
                elif 'boxes_lidar' in d and d.get('boxes_lidar') is not None:
                    loc = np.array(d.get('boxes_lidar'))[:, 0:3]
                else:
                    loc = np.zeros((len(names), 3))
                det_frames[fid] = {'name': np.array(names), 'location': np.array(loc)}
            except Exception:
                continue

        # build class list from cfg if possible
        try:
            from pcdet.config import cfg as _cfg_dbg
            class_names_dbg = list(getattr(_cfg_dbg, 'CLASS_NAMES', []))
        except Exception:
            class_names_dbg = []

        if len(class_names_dbg) == 0:
            # fallback to union of names
            names_union = set()
            for v in list(gt_frames.values()) + list(det_frames.values()):
                names_union.update([str(x) for x in v['name']])
            class_names_dbg = sorted(list(names_union))

        name_to_idx = {n: i for i, n in enumerate(class_names_dbg)}
        C = len(class_names_dbg)
        conf = np.zeros((C, C), dtype=int)

        # matching by nearest distance within threshold
        def _pairwise_matches(gt_loc, dt_loc, thresh=2.0):
            if len(gt_loc) == 0 or len(dt_loc) == 0:
                return []
            dists = np.linalg.norm(np.array(gt_loc)[:, None, :] - np.array(dt_loc)[None, :, :], axis=2)
            G, D = dists.shape
            inds = np.array([(i, j) for i in range(G) for j in range(D)])
            flat = dists.flatten()
            order = np.argsort(flat)
            used_g = set(); used_d = set()
            matches = []
            for idx in order:
                if flat[idx] > thresh:
                    break
                i, j = inds[idx]
                if i in used_g or j in used_d:
                    continue
                used_g.add(i); used_d.add(j)
                matches.append((i, j))
            return matches

        for fid, gt in gt_frames.items():
            dt = det_frames.get(fid, {'name': np.array([]), 'location': np.zeros((0, 3))})
            gt_names = [str(x) for x in gt['name']]
            dt_names = [str(x) for x in dt['name']]
            gt_loc = np.array(gt['location']) if gt['location'] is not None else np.zeros((len(gt_names), 3))
            dt_loc = np.array(dt['location']) if dt['location'] is not None else np.zeros((len(dt_names), 3))

            matches = _pairwise_matches(gt_loc, dt_loc, thresh=2.0)
            for gi, di in matches:
                gname = gt_names[gi] if gi < len(gt_names) else None
                dname = dt_names[di] if di < len(dt_names) else None
                if gname is None or dname is None:
                    continue
                gi_idx = name_to_idx.get(gname, None)
                di_idx = name_to_idx.get(dname, None)
                if gi_idx is None or di_idx is None:
                    continue
                conf[gi_idx, di_idx] += 1

        # save CSV
        try:
            csv_path = final_output_dir / 'confusion_matrix.csv'
            import csv as _csv
            with open(csv_path, 'w', newline='') as f:
                writer = _csv.writer(f)
                writer.writerow(['GT\\Pred'] + class_names_dbg)
                for i, gn in enumerate(class_names_dbg):
                    writer.writerow([gn] + conf[i].tolist())
            logger.info('Saved confusion matrix to %s' % str(csv_path))
            # log top mismatches for quick inspection
            row_sums = conf.sum(axis=1)
            for i, gn in enumerate(class_names_dbg):
                if row_sums[i] == 0:
                    continue
                # find top predicted class for this GT
                pred_idx = int(conf[i].argmax())
                # if pred_idx != i and conf[i, pred_idx] > 0:
                #     logger.info(f"GT {gn} most predicted as {class_names_dbg[pred_idx]}: {conf[i,pred_idx]} / {int(row_sums[i])}")
        except Exception as e:
            logger.exception('Failed to save confusion matrix: %s' % e)
    except Exception:
        logger.exception('Confusion-matrix debug failed')
    # --- 追加ここまで ---

    # result.pkl の作成は不要とのことなので削除しました（det_annos はそのまま評価に渡します）

    result_str, result_dict = dataset.evaluation(
        det_annos, class_names,
        eval_metric=cfg.MODEL.POST_PROCESSING.EVAL_METRIC,
        output_path=final_output_dir
     )

    # logger.info(result_str)
    ret_dict.update(result_dict)

    # --- 追加: ret_dict に基づき IoU ごとの mAP を計算して格納する ---
    try:
        import re
        iou_groups = {}
        for k, v in list(ret_dict.items()):
            # match keys like 'Car_3d_R40_30'
            m = re.match(r'(.+)_3d_R40_(\d+)$', k)
            if m:
                iou = m.group(2)
                try:
                    val = float(v)
                except Exception:
                    continue
                iou_groups.setdefault(iou, []).append(val)
        for iou, vals in iou_groups.items():
            if len(vals) > 0:
                mean_val = sum(vals) / len(vals)
            else:
                mean_val = 0.0
            ret_dict[f'mAP_3d_R40_{iou}'] = mean_val
    except Exception:
        logger.exception('Failed to compute mAP summary')

    # metrics_file has been prepared at the start of evaluation and will be appended to here.
    # 基本の列と評価値をフラットにして行を作成
    row = {'epoch': str(epoch_id), 'split': cfg.DATA_CONFIG.DATA_SPLIT['test']}
    for k, v in ret_dict.items():
        try:
            row[k] = float(v)
        except Exception:
            try:
                row[k] = v.item()
            except Exception:
                row[k] = str(v)

    # ファイルが存在しない場合はヘッダ付きで新規作成
    if not metrics_file.exists():
        with open(metrics_file, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerow(row)
    else:
        # 既存ファイルのヘッダを読み、必要ならヘッダを拡張して再書き込みする
        with open(metrics_file, 'r', newline='') as f:
            reader = csv.DictReader(f)
            existing_fields = reader.fieldnames or []
            existing_rows = list(reader)

        union_fields = existing_fields.copy()
        for k in row.keys():
            if k not in union_fields:
                union_fields.append(k)

        if union_fields == existing_fields:
            with open(metrics_file, 'a', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=existing_fields)
                writer.writerow(row)
        else:
            # ヘッダが拡張された場合は全行を新しいヘッダで再書き込み
            with open(metrics_file, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=union_fields)
                writer.writeheader()
                for r in existing_rows:
                    new_r = {k: r.get(k, '') for k in union_fields}
                    writer.writerow(new_r)
                writer.writerow({k: row.get(k, '') for k in union_fields})

    # --- 追加: ターミナルにも CSV ヘッダと値を出力 ---
    try:
        # 一貫した順序で表示するためのキー一覧を作成
        display_keys = ['epoch', 'split'] + [k for k in list(row.keys()) if k not in ('epoch', 'split')]
        header_line = ','.join(display_keys)
        value_line = ','.join([str(row.get(k, '')) for k in display_keys])
        logger.info('EVAL_CSV_HEADER: %s' % header_line)
        logger.info('EVAL_CSV_VALUES: %s' % value_line)
    except Exception:
        pass

    logger.info('Result is saved to %s' % final_output_dir)
    logger.info('****************Evaluation done.*****************')
    return ret_dict


if __name__ == '__main__':
    pass
