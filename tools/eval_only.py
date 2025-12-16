import _init_path
import argparse
import datetime
from pathlib import Path
import csv

import torch
from pcdet.config import cfg, cfg_from_list, cfg_from_yaml_file, log_config_to_file
from pcdet.datasets import build_dataloader
from pcdet.models import build_network
from pcdet.utils import common_utils
from tensorboardX import SummaryWriter
from eval_utils import eval_utils


def parse_config():
    parser = argparse.ArgumentParser(description='eval only')
    parser.add_argument('--cfg_file', type=str, default=None, help='specify the config for evaluation')
    parser.add_argument('--batch_size', type=int, default=None, required=False, help='batch size for evaluation')
    parser.add_argument('--workers', type=int, default=4, help='number of workers for dataloader')
    parser.add_argument('--ckpt', type=str, default=None, help='checkpoint to evaluate')
    parser.add_argument('--extra_tag', type=str, default='default', help='extra tag for this evaluation')
    parser.add_argument('--save_to_file', action='store_true', default=False, help='save predictions to disk')
    parser.add_argument('--infer_time', action='store_true', default=False, help='measure inference time')
    parser.add_argument('--launcher', choices=['none', 'pytorch', 'slurm'], default='none')
    parser.add_argument('--local_rank', type=int, default=0)
    parser.add_argument('--tcp_port', type=int, default=18888)
    parser.add_argument('--set', dest='set_cfgs', default=None, nargs=argparse.REMAINDER)
    args = parser.parse_args()

    cfg_from_yaml_file(args.cfg_file, cfg)
    cfg.TAG = Path(args.cfg_file).stem
    cfg.EXP_GROUP_PATH = '/'.join(args.cfg_file.split('/')[1:-1])
    if args.set_cfgs is not None:
        cfg_from_list(args.set_cfgs, cfg)
    return args, cfg


def main():
    args, cfg = parse_config()
    if args.launcher == 'none':
        dist_test = False
        total_gpus = 1
    else:
        total_gpus, cfg.LOCAL_RANK = getattr(common_utils, 'init_dist_%s' % args.launcher)(args.tcp_port, args.local_rank, backend='nccl')
        dist_test = True

    if args.batch_size is None:
        args.batch_size = cfg.OPTIMIZATION.BATCH_SIZE_PER_GPU
    else:
        args.batch_size = args.batch_size // (1 if not dist_test else torch.cuda.device_count())

    output_dir = cfg.ROOT_DIR / 'output' / cfg.EXP_GROUP_PATH / cfg.TAG / args.extra_tag
    timestamp = datetime.datetime.now().strftime('%Y%m%d%H%M')
    final_output_dir = output_dir / 'eval' / timestamp
    final_output_dir.mkdir(parents=True, exist_ok=True)
    eval_output_dir = final_output_dir

    # create metrics csv at timestamp root
    metrics_file = final_output_dir / f"{cfg.TAG}_{timestamp}.csv"
    if not metrics_file.exists():
        try:
            with open(metrics_file, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=['epoch', 'split'])
                writer.writeheader()
        except Exception:
            pass

    log_file = eval_output_dir / ('log_eval_%s.txt' % datetime.datetime.now().strftime('%Y%m%d-%H%M%S'))
    logger = common_utils.create_logger(log_file, rank=cfg.LOCAL_RANK)
    log_config_to_file(cfg, logger=logger)

    test_set, test_loader, sampler = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        batch_size=args.batch_size,
        dist=dist_test, workers=args.workers, logger=logger, training=False
    )

    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=test_set)
    # load checkpoint
    if args.ckpt is None:
        logger.error('No --ckpt provided for eval_only')
        return
    model.load_params_from_file(filename=args.ckpt, logger=logger, to_cpu=dist_test)
    model.cuda()

    # run single eval
    eval_utils.eval_one_epoch(cfg, args, model, test_loader, epoch_id='eval_only', logger=logger, dist_test=dist_test, result_dir=eval_output_dir)


if __name__ == '__main__':
    main()
