#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import Config
from src.dataset import get_dataloaders
from src.model import build_model
from src.trainer import train


def compute_class_weights(train_loader, num_classes: int):
    counts = [0] * num_classes
    for _, targets, _ in train_loader:
        for t in targets.tolist():
            counts[t] += 1
    total = sum(counts)
    weights = [total / (num_classes * c) if c > 0 else 1.0 for c in counts]
    return torch.tensor(weights, dtype=torch.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--task", choices=["1.1", "1.2"], required=True)
    parser.add_argument("--data-root", type=Path, default=None)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent

    if args.config and args.config.exists():
        config = Config.from_yaml(args.config)
    else:
        config = Config()
        if args.task == "1.1":
            config.epochs = 30
            config.strong_aug = False
        elif args.task == "1.2":
            config.pretrained = True
            config.freeze_backbone_epochs = 5
            config.epochs = 40
            config.learning_rate = 3e-4
            config.weight_decay = 1e-4
            config.label_smoothing = 0.1
            config.lr_schedule = "cosine"
            config.warmup_epochs = 3
            config.backbone_lr_scale = 0.1
            config.optimizer_type = "adamw"
            config.dropout = 0.3
            config.strong_aug = False
            config.use_class_weights = False
            config.mixup_alpha = 0.0

    if args.data_root is not None:
        config.data_root = Path(args.data_root).resolve()
    else:
        config.data_root = (project_root / "data" / "chest_xray").resolve()
    if not config.data_root.is_dir():
        raise SystemExit(
            f"Data root not found: {config.data_root}\n"
            "Set --data-root or place data at project_root/data/chest_xray (train/val/test with NORMAL and PNEUMONIA)."
        )

    task_name = "task1_1_scratch" if args.task == "1.1" else "task1_2_finetune"
    config.for_task(task_name)
    config.output_dir = (project_root / config.output_dir).resolve()
    config.checkpoint_dir = (project_root / config.checkpoint_dir).resolve()
    config.log_dir = (project_root / config.log_dir).resolve()

    strong_aug = getattr(config, "strong_aug", True)
    train_loader, val_loader, test_loader = get_dataloaders(
        config.data_root,
        image_size=config.image_size,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        strong_aug=strong_aug,
    )
    if getattr(config, "use_class_weights", False):
        config.class_weights = compute_class_weights(train_loader, config.num_classes)
    else:
        config.class_weights = None
    model = build_model(
        num_classes=config.num_classes,
        pretrained=config.pretrained,
        freeze_backbone=config.freeze_backbone_epochs > 0,
        dropout=getattr(config, "dropout", 0.0),
    )
    train(model, train_loader, val_loader, config)
    print(f"Training done. Checkpoints: {config.checkpoint_dir}, Logs: {config.log_dir}")


if __name__ == "__main__":
    main()
