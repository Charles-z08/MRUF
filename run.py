import gc
import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from config import get_config_regression
from data_loader import MMDataLoader
from trains import ATIO
from utils import assign_gpu, setup_seed
from trains.singleTask.model import mruf
from trains.singleTask.distillnets import get_distillation_kernel, get_distillation_kernel_homo
from trains.singleTask.misc import softmax

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:2"
logger = logging.getLogger('MMSA')


def _set_logger(log_dir, model_name, dataset_tag, verbose_level):
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file_path = log_dir / f"{model_name}-{dataset_tag}.log"

    logger = logging.getLogger('MMSA')
    logger.handlers.clear()
    logger.setLevel(logging.DEBUG)

    fh = logging.FileHandler(log_file_path)
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter('%(asctime)s - %(name)s [%(levelname)s] - %(message)s'))
    logger.addHandler(fh)

    stream_level = {0: logging.ERROR, 1: logging.INFO, 2: logging.DEBUG}
    ch = logging.StreamHandler()
    ch.setLevel(stream_level[verbose_level])
    ch.setFormatter(logging.Formatter('%(name)s - %(message)s'))
    logger.addHandler(ch)
    return logger


def _get_corruption_tag(args):
    modality = str(getattr(args, 'corrupt_modality', 'none') or 'none').lower()
    ctype = str(getattr(args, 'corrupt_type', 'none') or 'none').lower()
    ratio = float(getattr(args, 'corrupt_ratio', 0.0) or 0.0)
    std = float(getattr(args, 'corrupt_std', 0.0) or 0.0)
    split = str(getattr(args, 'corrupt_split', 'test') or 'test').lower()
    if modality == 'none' or ctype == 'none' or (ratio <= 0 and std <= 0):
        return 'clean'
    sev = f"r{ratio:g}" if ctype != 'gaussian' else f"s{std:g}"
    return f"{split}-{modality}-{ctype}-{sev}"


def MRUF_run(
    model_name, dataset_name, config=None, config_file="", seeds=[], is_tune=False,
    tune_times=500, feature_T="", feature_A="", feature_V="",
    model_save_dir="", res_save_dir="", log_dir="",
    gpu_ids=[0], num_workers=4, verbose_level=1, mode='', is_distill=False
):
    model_name = model_name.lower()
    dataset_name = dataset_name.lower()

    config_file = Path(config_file) if config_file != "" else Path(__file__).parent / "config" / "config.json"
    if not config_file.is_file():
        raise ValueError(f"Config file {str(config_file)} not found.")

    model_save_dir = Path(model_save_dir) if model_save_dir != "" else Path.home() / "MMSA" / "saved_models"
    model_save_dir.mkdir(parents=True, exist_ok=True)
    res_save_dir = Path(res_save_dir) if res_save_dir != "" else Path.home() / "MMSA" / "results"
    res_save_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path(log_dir) if log_dir != "" else Path.home() / "MMSA" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    seeds = seeds if seeds != [] else [1111, 1112, 1113, 1114, 1115]

    args = get_config_regression(model_name, dataset_name, config_file)
    args.is_distill = is_distill
    args.mode = mode

    model_save_path = model_save_dir / f"{args['model_name']}-{args['dataset_name']}.pth"
    args['model_save_path'] = model_save_path
    args.model_save_path = model_save_path

    device = assign_gpu(gpu_ids)
    args['device'] = device
    args.device = device
    args['train_mode'] = 'regression'
    args.train_mode = 'regression'
    args['feature_T'] = feature_T
    args['feature_A'] = feature_A
    args['feature_V'] = feature_V
    args.feature_T = feature_T
    args.feature_A = feature_A
    args.feature_V = feature_V

    if config:
        for k, v in config.items():
            args[k] = v
            setattr(args, k, v)

    with open(config_file, 'r') as f:
        full_cfg = json.load(f)

    ds_root = full_cfg["datasetCommonParams"]["dataset_root_dir"]
    ds_cfg = full_cfg["datasetCommonParams"][dataset_name]
    split_key = "aligned" if args.need_data_aligned else "unaligned"
    sub_cfg = ds_cfg[split_key]

    feature_path = str(Path(ds_root) / sub_cfg["featurePath"])
    args['featurePath'] = feature_path
    args.featurePath = feature_path
    args['feature_dims'] = sub_cfg["feature_dims"]
    args.feature_dims = sub_cfg["feature_dims"]
    args['train_samples'] = sub_cfg["train_samples"]
    args.train_samples = sub_cfg["train_samples"]
    args['num_classes'] = sub_cfg["num_classes"]
    args.num_classes = sub_cfg["num_classes"]
    args['language'] = sub_cfg["language"]
    args.language = sub_cfg["language"]
    args['KeyEval'] = sub_cfg["KeyEval"]
    args.KeyEval = sub_cfg["KeyEval"]
    args['alignment'] = split_key
    args.alignment = split_key

    corruption_tag = _get_corruption_tag(args)
    dataset_tag = f"{dataset_name}-{split_key}-{corruption_tag}" if mode == 'test' else f"{dataset_name}-{split_key}"
    _set_logger(log_dir, model_name, dataset_tag, verbose_level)

    model_results = []
    csv_file = res_save_dir / ("corruption" if mode == 'test' else "normal")
    csv_file.mkdir(parents=True, exist_ok=True)
    csv_file = csv_file / f"{dataset_name}-{split_key}.csv"

    for i, seed in enumerate(seeds):
        setup_seed(seed)
        args['cur_seed'] = i + 1
        args.cur_seed = i + 1
        result = _run(args, num_workers, is_tune)
        model_results.append(result)

        if mode == 'test':
            header = [
                "Model", "Seed", "CorruptSplit", "CorruptModality", "CorruptType", "CorruptRatio", "CorruptStd"
            ] + list(result.keys())
            if csv_file.is_file():
                df = pd.read_csv(csv_file)
                if list(df.columns) != header:
                    df = pd.DataFrame(columns=header)
            else:
                df = pd.DataFrame(columns=header)
            row = [
                model_name, seed,
                getattr(args, 'corrupt_split', 'test'),
                getattr(args, 'corrupt_modality', 'none'),
                getattr(args, 'corrupt_type', 'none'),
                float(getattr(args, 'corrupt_ratio', 0.0) or 0.0),
                float(getattr(args, 'corrupt_std', 0.0) or 0.0),
            ] + [float(result[k]) * 100 if k != 'Loss' else float(result[k]) for k in result.keys()]
            df.loc[len(df)] = row
            df.to_csv(csv_file, index=False)
            logger.info(f"Saved test results to {csv_file}")
        elif args.is_distill:
            criterions = list(result.keys())
            header = ["Model", "Seed"] + criterions + ["lambda_router", "lambda_mca"]
            if csv_file.is_file():
                df = pd.read_csv(csv_file)
                if list(df.columns) != header:
                    df = pd.DataFrame(columns=header)
            else:
                df = pd.DataFrame(columns=header)
            row = [model_name, seed]
            for c in criterions:
                val = float(result[c])
                row.append(round(val * 100, 2))
            use_router = bool(getattr(args, "use_router", True))
            use_mca = bool(getattr(args, "use_mca", True))
            lambda_router_raw = float(getattr(args, "lambda_router", 0.0))
            lambda_mca_raw = float(getattr(args, "lambda_mca", 0.0))
            row.extend([
                lambda_router_raw if use_router else 0.0,
                lambda_mca_raw if use_mca else 0.0,
            ])
            df.loc[len(df)] = row
            df.to_csv(csv_file, index=False)
            logger.info(f"Append results of seed {seed} to {csv_file}.")


def _run(args, num_workers=4, is_tune=False, from_sena=False):
    dataloader = MMDataLoader(args, num_workers)

    if args.is_distill:
        print("training for MRUF")
        args.gd_size_low = 64
        args.w_losses_low = [1, 10]
        args.metric_low = 'l1'
        args.gd_size_high = 32
        args.w_losses_high = [1, 10]
        args.metric_high = 'l1'
        to_idx = [0, 1, 2]
        from_idx = [0, 1, 2]
        assert len(from_idx) >= 1

        model_mruf = getattr(mruf, 'MRUF')(args)
        model_distill_homo = getattr(get_distillation_kernel_homo, 'DistillationKernel')(
            n_classes=1,
            hidden_size=args.dst_feature_dim_nheads[0],
            gd_size=args.gd_size_low,
            to_idx=to_idx, from_idx=from_idx,
            gd_prior=softmax([0, 0, 1, 0, 1, 0], 0.25),
            gd_reg=10,
            w_losses=args.w_losses_low,
            metric=args.metric_low,
            alpha=1 / 8,
            hyp_params=args
        )
        model_distill_hetero = getattr(get_distillation_kernel, 'DistillationKernel')(
            n_classes=1,
            hidden_size=args.dst_feature_dim_nheads[0] * 2,
            gd_size=args.gd_size_high,
            to_idx=to_idx, from_idx=from_idx,
            gd_prior=softmax([0, 0, 1, 0, 1, 1], 0.25),
            gd_reg=10,
            w_losses=args.w_losses_high,
            metric=args.metric_high,
            alpha=1 / 8,
            hyp_params=args
        )
        model_mruf, model_distill_homo, model_distill_hetero = model_mruf.cuda(), model_distill_homo.cuda(), model_distill_hetero.cuda()
        model = [model_mruf, model_distill_homo, model_distill_hetero]
    else:
        print("testing phase for MRUF")
        model = getattr(mruf, 'MRUF')(args)
        model = model.cuda()

    trainer = ATIO().getTrain(args)

    split_tag = getattr(args, 'alignment', None)
    if split_tag is None:
        split_tag = 'aligned' if args.need_data_aligned else 'unaligned'
    exp_tag = f"{args.dataset_name}-{split_tag}"
    ckpt_dir = os.path.join('./pt', exp_tag)
    os.makedirs(ckpt_dir, exist_ok=True)
    best_path = os.path.join(ckpt_dir, 'best.pth')
    latest_path = os.path.join(ckpt_dir, 'latest.pth')

    if args.mode == 'test':
        if not os.path.exists(best_path):
            raise FileNotFoundError(f"Best checkpoint not found: {best_path}")
        core_model = model[0] if args.is_distill else model
        core_model.load_state_dict(torch.load(best_path))
        results = trainer.do_test(core_model, dataloader['test'], mode="TEST")
    else:
        epoch_results = trainer.do_train(model, dataloader, return_epoch_results=from_sena)
        core_model = model[0] if args.is_distill else model
        if not os.path.exists(best_path):
            torch.save(core_model.state_dict(), best_path)
        if not os.path.exists(latest_path):
            torch.save(core_model.state_dict(), latest_path)
        core_model.load_state_dict(torch.load(best_path))
        results = trainer.do_test(core_model, dataloader['test'], mode="TEST")
        del model
        torch.cuda.empty_cache()
        gc.collect()
        time.sleep(1)

    return results