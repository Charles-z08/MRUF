"""
Training / testing script for MRUF experiments.
Supports clean training and test-time corruption evaluation.
"""

import argparse
from run import MRUF_run


def parse_args():
    parser = argparse.ArgumentParser(description="Train / Test MRUF model")
    parser.add_argument("--dataset", type=str, choices=["mosi", "mosei"], default="mosi")

    group = parser.add_mutually_exclusive_group()
    group.add_argument("--aligned", action="store_true", help="Use aligned features")
    group.add_argument("--unaligned", action="store_true", help="Use unaligned features")

    parser.add_argument("--mode", type=str, choices=["train", "test"], default="train")
    parser.add_argument("--no_distill", action="store_true", help="Disable distillation kernels")
    parser.add_argument("--gpus", type=str, default="0", help='GPU ids, e.g. "0" or "0,1"')
    parser.add_argument("--seeds", type=str, default="1111", help='Random seeds, comma-separated, e.g. "1111,1112,1113"')
    parser.add_argument("--config_file", type=str, default="", help="Path to config.json")
    parser.add_argument("--model_save_dir", type=str, default="./pt", help="Directory to save checkpoints")
    parser.add_argument("--res_save_dir", type=str, default="./results", help="Directory to save results")
    parser.add_argument("--log_dir", type=str, default="./log", help="Directory to save logs")
    parser.add_argument("--verbose", type=int, default=1, choices=[0, 1, 2])

    # Test-time corruption controls
    parser.add_argument("--corrupt_split", type=str, default="test", choices=["train", "valid", "test"],
                        help="Which split receives corruption. Default: test")
    parser.add_argument("--corrupt_modality", type=str, default="none",
                        choices=["none", "text", "vision", "audio"],
                        help="Target modality for corruption")
    parser.add_argument("--corrupt_type", type=str, default="none",
                        choices=["none", "token_mask", "dropout", "feature_dropout", "gaussian", "time_mask", "span_mask"],
                        help="Corruption type")
    parser.add_argument("--corrupt_ratio", type=float, default=0.0,
                        help="Mask/drop ratio for token_mask / dropout / time_mask")
    parser.add_argument("--corrupt_std", type=float, default=0.0,
                        help="Gaussian noise std for feature corruption")
    parser.add_argument("--corrupt_seed", type=int, default=2026,
                        help="Base seed for deterministic test-time corruption")
    parser.add_argument("--text_mask_id", type=int, default=103,
                        help="[MASK] token id for BERT text corruption")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    gpu_ids = [int(x) for x in args.gpus.split(",") if x.strip() != ""]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip() != ""]
    is_distill = not args.no_distill
    need_data_aligned = False if args.unaligned else True

    config_override = {
        "need_data_aligned": need_data_aligned,
        "need_model_aligned": need_data_aligned,
        "corrupt_split": args.corrupt_split,
        "corrupt_modality": args.corrupt_modality,
        "corrupt_type": args.corrupt_type,
        "corrupt_ratio": args.corrupt_ratio,
        "corrupt_std": args.corrupt_std,
        "corrupt_seed": args.corrupt_seed,
        "text_mask_id": args.text_mask_id,
    }

    MRUF_run(
        model_name="mruf",
        dataset_name=args.dataset,
        config=config_override,
        config_file=args.config_file,
        seeds=seeds,
        is_tune=False,
        model_save_dir=args.model_save_dir,
        res_save_dir=args.res_save_dir,
        log_dir=args.log_dir,
        mode=args.mode,
        is_distill=is_distill,
        gpu_ids=gpu_ids,
        num_workers=4,
        verbose_level=args.verbose,
    )