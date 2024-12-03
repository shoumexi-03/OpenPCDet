import _init_path
import argparse
import datetime
import glob
import os
from pathlib import Path
from test import repeat_eval_ckpt

import torch
import torch.nn as nn
from tensorboardX import SummaryWriter

from pcdet.config import cfg, cfg_from_list, cfg_from_yaml_file, log_config_to_file
from pcdet.datasets import build_dataloader
from pcdet.models import build_network, model_fn_decorator
from pcdet.utils import common_utils
from train_utils.optimization import build_optimizer, build_scheduler
from train_utils.train_utils import train_model


def parse_config():
    parser = argparse.ArgumentParser(description='arg parser')
    parser.add_argument('--cfg_file', type=str, default=None, help='トレーニング用の設定ファイルを指定する')

    parser.add_argument('--batch_size', type=int, default=None, required=False, help='トレーニングのバッチサイズ')
    parser.add_argument('--epochs', type=int, default=None, required=False, help='トレーニングのエポック数')
    parser.add_argument('--workers', type=int, default=4, help='データローダーのワーカー数')
    parser.add_argument('--extra_tag', type=str, default='default', help='この実験のための追加タグ')
    parser.add_argument('--ckpt', type=str, default=None, help='開始時のチェックポイント')
    parser.add_argument('--pretrained_model', type=str, default=None, help='事前学習済みモデル')
    parser.add_argument('--launcher', choices=['none', 'pytorch', 'slurm'], default='none', help='分散トレーニングのランチャー')
    parser.add_argument('--tcp_port', type=int, default=18888, help='分散トレーニング用のTCPポート')
    parser.add_argument('--sync_bn', action='store_true', default=False, help='同期バッチ正規化を使用するかどうか')
    parser.add_argument('--fix_random_seed', action='store_true', default=False, help='ランダムシードを固定するかどうか')
    parser.add_argument('--ckpt_save_interval', type=int, default=1, help='チェックポイントを保存するエポック間隔')
    parser.add_argument('--local_rank', type=int, default=0, help='分散トレーニングのローカルランク')
    parser.add_argument('--max_ckpt_save_num', type=int, default=30, help='保存する最大チェックポイント数')
    parser.add_argument('--merge_all_iters_to_one_epoch', action='store_true', default=False, help='全てのイテレーションを1つのエポックにまとめるかどうか')
    parser.add_argument('--set', dest='set_cfgs', default=None, nargs=argparse.REMAINDER, help='必要に応じて追加の設定キーを設定する')

    parser.add_argument('--max_waiting_mins', type=int, default=0, help='最大待機時間（分）')
    parser.add_argument('--start_epoch', type=int, default=0, help='開始エポック')
    parser.add_argument('--num_epochs_to_eval', type=int, default=0, help='評価するチェックポイントの数')
    parser.add_argument('--save_to_file', action='store_true', default=False, help='ファイルに保存するかどうか')
    
    parser.add_argument('--use_tqdm_to_record', action='store_true', default=False, help='Trueの場合、中間損失はファイルに記録されず、tqdmのみが使用される')
    parser.add_argument('--logger_iter_interval', type=int, default=50, help='ログ出力の間隔（イテレーション単位）')
    parser.add_argument('--ckpt_save_time_interval', type=int, default=300, help='チェックポイントの保存間隔（秒単位）')
    parser.add_argument('--wo_gpu_stat', action='store_true', help='GPUの状態を表示しない')
    parser.add_argument('--use_amp', action='store_true', help='混合精度トレーニングを使用するかどうか')

    args = parser.parse_args()

    cfg_from_yaml_file(args.cfg_file, cfg)
    cfg.TAG = Path(args.cfg_file).stem
    cfg.EXP_GROUP_PATH = '/'.join(args.cfg_file.split('/')[1:-1])  # 'cfgs'と'xxxx.yaml'を除去する
    
    args.use_amp = args.use_amp or cfg.OPTIMIZATION.get('USE_AMP', False)

    if args.set_cfgs is not None:
        cfg_from_list(args.set_cfgs, cfg)

    return args, cfg


def main():
    args, cfg = parse_config()
    if args.launcher == 'none':
        dist_train = False
        total_gpus = 1
    else:
        total_gpus, cfg.LOCAL_RANK = getattr(common_utils, 'init_dist_%s' % args.launcher)(
            args.tcp_port, args.local_rank, backend='nccl'
        )
        dist_train = True

    if args.batch_size is None:
        args.batch_size = cfg.OPTIMIZATION.BATCH_SIZE_PER_GPU
    else:
        assert args.batch_size % total_gpus == 0, 'バッチサイズはGPUの数に一致する必要があります'
        args.batch_size = args.batch_size // total_gpus

    args.epochs = cfg.OPTIMIZATION.NUM_EPOCHS if args.epochs is None else args.epochs

    if args.fix_random_seed:
        common_utils.set_random_seed(666 + cfg.LOCAL_RANK)

    # 出力ディレクトリの設定
    output_dir = cfg.ROOT_DIR / 'output' / cfg.EXP_GROUP_PATH / cfg.TAG / args.extra_tag
    ckpt_dir = output_dir / 'ckpt'
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # ログファイルの設定
    log_file = output_dir / ('train_%s.log' % datetime.datetime.now().strftime('%Y%m%d-%H%M%S'))
    logger = common_utils.create_logger(log_file, rank=cfg.LOCAL_RANK)

    # ログの記録開始
    logger.info('**********************Start logging**********************')
    gpu_list = os.environ['CUDA_VISIBLE_DEVICES'] if 'CUDA_VISIBLE_DEVICES' in os.environ.keys() else 'ALL'
    logger.info('CUDA_VISIBLE_DEVICES=%s' % gpu_list)

    if dist_train:
        logger.info('分散モードでのトレーニング: total_batch_size: %d' % (total_gpus * args.batch_size))
    else:
        logger.info('単一プロセスでのトレーニング')
        
    for key, val in vars(args).items():
        logger.info('{:16} {}'.format(key, val))
    log_config_to_file(cfg, logger=logger)
    if cfg.LOCAL_RANK == 0:
        os.system('cp %s %s' % (args.cfg_file, output_dir))

    # TensorBoard用のログ設定
    tb_log = SummaryWriter(log_dir=str(output_dir / 'tensorboard')) if cfg.LOCAL_RANK == 0 else None

    logger.info("----------- データローダー、ネットワーク、オプティマイザの作成 -----------")
    train_set, train_loader, train_sampler = build_dataloader(
        dataset_cfg=cfg.DATA_CONFIG,
        class_names=cfg.CLASS_NAMES,
        batch_size=args.batch_size,
        dist=dist_train, workers=args.workers,
        logger=logger,
        training=True,
        merge_all_iters_to_one_epoch=args.merge_all_iters_to_one_epoch,
        total_epochs=args.epochs,
        seed=666 if args.fix_random_seed else None
    )

    # ネットワークの構築
    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=train_set)
    if args.sync_bn:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model.cuda()

    optimizer = build_optimizer(model, cfg.OPTIMIZATION)

    # チェックポイントの読み込み
    start_epoch = it = 0
    last_epoch = -1
    if args.pretrained_model is not None:
        model.load_params_from_file(filename=args.pretrained_model, to_cpu=dist_train, logger=logger)

    if args.ckpt is not None:
        it, start_epoch = model.load_params_with_optimizer(args.ckpt, to_cpu=dist_train, optimizer=optimizer, logger=logger)
        last_epoch = start_epoch + 1
    else:
        ckpt_list = glob.glob(str(ckpt_dir / '*.pth'))
              
        if len(ckpt_list) > 0:
            ckpt_list.sort(key=os.path.getmtime)
            while len(ckpt_list) > 0:
                try:
                    it, start_epoch = model.load_params_with_optimizer(
                        ckpt_list[-1], to_cpu=dist_train, optimizer=optimizer, logger=logger
                    )
                    last_epoch = start_epoch + 1
                    break
                except:
                    ckpt_list = ckpt_list[:-1]

    # 分散データ並列のラップを行う前にモデルをトレーニングモードに設定
    model.train()
    if dist_train:
        model = nn.parallel.DistributedDataParallel(model, device_ids=[cfg.LOCAL_RANK % torch.cuda.device_count()])
    logger.info(f'----------- モデル {cfg.MODEL.NAME} の作成完了, パラメータ数: {sum([m.numel() for m in model.parameters()])} -----------')
    logger.info(model)

    # 学習率スケジューラの構築
    lr_scheduler, lr_warmup_scheduler = build_scheduler(
        optimizer, total_iters_each_epoch=len(train_loader), total_epochs=args.epochs,
        last_epoch=last_epoch, optim_cfg=cfg.OPTIMIZATION
    )

    # -----------------------トレーニング開始---------------------------
    logger.info('**********************トレーニング開始 %s/%s(%s)**********************'
                % (cfg.EXP_GROUP_PATH, cfg.TAG, args.extra_tag))

    train_model(
        model,
        optimizer,
        train_loader,
        model_func=model_fn_decorator(),
        lr_scheduler=lr_scheduler,
        optim_cfg=cfg.OPTIMIZATION,
        start_epoch=start_epoch,
        total_epochs=args.epochs,
        start_iter=it,
        rank=cfg.LOCAL_RANK,
        tb_log=tb_log,
        ckpt_save_dir=ckpt_dir,
        train_sampler=train_sampler,
        lr_warmup_scheduler=lr_warmup_scheduler,
        ckpt_save_interval=args.ckpt_save_interval,
        max_ckpt_save_num=args.max_ckpt_save_num,
        merge_all_iters_to_one_epoch=args.merge_all_iters_to_one_epoch, 
        logger=logger, 
        logger_iter_interval=args.logger_iter_interval,
        ckpt_save_time_interval=args.ckpt_save_time_interval,
        use_logger_to_record=not args.use_tqdm_to_record, 
        show_gpu_stat=not args.wo_gpu_stat,
        use_amp=args.use_amp,
        cfg=cfg
    )

    # 共有メモリのクリーンアップ
    if hasattr(train_set, 'use_shared_memory') and train_set.use_shared_memory:
        train_set.clean_shared_memory()

    logger.info('**********************トレーニング終了 %s/%s(%s)**********************\n\n\n'
                % (cfg.EXP_GROUP_PATH, cfg.TAG, args.extra_tag))

    # logger.info('**********************評価開始 %s/%s(%s)**********************' %
    #             (cfg.EXP_GROUP_PATH, cfg.TAG, args.extra_tag))
    # test_set, test_loader, sampler = build_dataloader(
    #     dataset_cfg=cfg.DATA_CONFIG,
    #     class_names=cfg.CLASS_NAMES,
    #     batch_size=args.batch_size,
    #     dist=dist_train, workers=args.workers, logger=logger, training=False
    # )
    # eval_output_dir = output_dir / 'eval' / 'eval_with_train'
    # eval_output_dir.mkdir(parents=True, exist_ok=True)
    # args.start_epoch = max(args.epochs - args.num_epochs_to_eval, 0)  # 最後のargs.num_epochs_to_evalエポックのみを評価する

    # repeat_eval_ckpt(
    #     model.module if dist_train else model,
    #     test_loader, args, eval_output_dir, logger, ckpt_dir,
    #     dist_test=dist_train
    # )
    # logger.info('**********************評価終了 %s/%s(%s)**********************' %
    #             (cfg.EXP_GROUP_PATH, cfg.TAG, args.extra_tag))


if __name__ == '__main__':
    main()
