import random
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _mixup(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    alpha: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    if alpha <= 0:
        return inputs, targets, torch.arange(inputs.size(0), device=inputs.device), 1.0
    lam = random.betavariate(alpha, alpha)
    idx = torch.randperm(inputs.size(0), device=inputs.device)
    mixed = lam * inputs + (1 - lam) * inputs[idx]
    return mixed, targets[idx], idx, lam


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    device: torch.device,
    train: bool,
    mixup_alpha: float = 0.0,
) -> tuple[float, float]:
    model.train(train)
    total_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc="Train" if train else "Val", leave=False)
    for inputs, targets, _ in pbar:
        inputs, targets = inputs.to(device), targets.to(device)
        if train and mixup_alpha > 0:
            inputs, targets_b, idx, lam = _mixup(inputs, targets, mixup_alpha)
            if optimizer is not None:
                optimizer.zero_grad()
            outputs = model(inputs)
            loss = lam * criterion(outputs, targets) + (1 - lam) * criterion(outputs, targets_b)
            if optimizer is not None:
                loss.backward()
                optimizer.step()
            preds = outputs.argmax(dim=1)
            correct += (lam * (preds == targets).float() + (1 - lam) * (preds == targets_b).float()).sum().item()
        else:
            if train and optimizer is not None:
                optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            if train and optimizer is not None:
                loss.backward()
                optimizer.step()
            preds = outputs.argmax(dim=1)
            correct += (preds == targets).sum().item()
        total += inputs.size(0)
        total_loss += loss.item() * inputs.size(0)
        pbar.set_postfix(loss=loss.item(), acc=100.0 * correct / total)

    return total_loss / total, 100.0 * correct / total


def _param_groups(model: nn.Module, lr: float, backbone_lr_scale: float):
    backbone_params = []
    fc_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "fc" in name:
            fc_params.append(p)
        else:
            backbone_params.append(p)
    return [
        {"params": backbone_params, "lr": lr * backbone_lr_scale},
        {"params": fc_params, "lr": lr},
    ]


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config,
    checkpoint_path: Optional[Path] = None,
) -> nn.Module:
    set_seed(config.seed)
    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    class_weights = getattr(config, "class_weights", None)
    if class_weights is not None and getattr(config, "use_class_weights", False):
        class_weights = class_weights.to(device)
    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=config.label_smoothing,
    )
    backbone_lr_scale = getattr(config, "backbone_lr_scale", 1.0)
    optimizer_type = getattr(config, "optimizer_type", "sgd")

    if backbone_lr_scale != 1.0 and getattr(config, "pretrained", False):
        param_groups = _param_groups(model, config.learning_rate, backbone_lr_scale)
    else:
        param_groups = model.parameters()

    if optimizer_type == "adamw":
        optimizer = torch.optim.AdamW(
            param_groups,
            weight_decay=config.weight_decay,
        )
    else:
        if isinstance(param_groups, list):
            optimizer = torch.optim.SGD(
                param_groups,
                momentum=config.momentum,
                weight_decay=config.weight_decay,
            )
        else:
            optimizer = torch.optim.SGD(
                param_groups,
                lr=config.learning_rate,
                momentum=config.momentum,
                weight_decay=config.weight_decay,
            )

    lr_schedule = getattr(config, "lr_schedule", "plateau")
    warmup_epochs = getattr(config, "warmup_epochs", 0)
    if backbone_lr_scale != 1.0 and getattr(config, "pretrained", False):
        base_lrs = [config.learning_rate * backbone_lr_scale, config.learning_rate]
    else:
        base_lrs = [config.learning_rate] * len(optimizer.param_groups)

    if lr_schedule == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config.epochs, eta_min=config.learning_rate * 0.01
        )
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=3
        )

    config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    config.log_dir.mkdir(parents=True, exist_ok=True)
    config.output_dir.mkdir(parents=True, exist_ok=True)

    tricks = []
    if getattr(config, "label_smoothing", 0) > 0:
        tricks.append(f"Label smoothing: {config.label_smoothing}")
    if getattr(config, "lr_schedule", "plateau") == "cosine":
        tricks.append("LR schedule: CosineAnnealingLR (ref [2])")
    else:
        tricks.append("LR schedule: ReduceLROnPlateau(mode=min, factor=0.5, patience=3)")
    if getattr(config, "warmup_epochs", 0) > 0:
        tricks.append(f"LR warmup: {config.warmup_epochs} epochs (ref [2])")
    if getattr(config, "backbone_lr_scale", 1.0) != 1.0:
        tricks.append(f"Backbone LR scale: {config.backbone_lr_scale} (ref [2])")
    if getattr(config, "mixup_alpha", 0) > 0:
        tricks.append(f"Mixup alpha: {config.mixup_alpha} (ref [2])")
    if getattr(config, "use_class_weights", False):
        tricks.append("Class weights (inverse frequency)")
    if getattr(config, "strong_aug", False):
        tricks.append("Strong aug: vertical flip, affine, random erasing")
    if getattr(config, "dropout", 0) > 0:
        tricks.append(f"Dropout: {config.dropout} (head regularization)")
    if getattr(config, "optimizer_type", "sgd") != "sgd":
        tricks.append(f"Optimizer: {config.optimizer_type.upper()} (ref [2])")

    with open(config.output_dir / "implementation_details.txt", "w") as f:
        f.write("Implementation details\n")
        f.write("====================\n")
        f.write(f"Network: ResNet-18 ({'ImageNet pretrained' if config.pretrained else 'random init'})\n")
        f.write(f"Num classes: {config.num_classes}\n")
        f.write(f"Image size: {config.image_size}\n")
        f.write(f"Batch size: {config.batch_size}\n")
        f.write(f"Epochs: {config.epochs}\n")
        f.write(f"Learning rate: {config.learning_rate}\n")
        f.write(f"Weight decay: {config.weight_decay}\n")
        f.write(f"Momentum: {config.momentum}\n")
        f.write(f"Optimizer: SGD\n")
        f.write(f"Freeze backbone epochs: {config.freeze_backbone_epochs}\n")
        if tricks:
            f.write("Tricks (ref [2] Bag of Tricks): " + "; ".join(tricks) + "\n")

    writer = SummaryWriter(config.log_dir)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = 0.0
    for epoch in range(1, config.epochs + 1):
        if config.freeze_backbone_epochs > 0 and epoch == config.freeze_backbone_epochs + 1:
            for param in model.parameters():
                param.requires_grad = True
            backbone_lr_scale = getattr(config, "backbone_lr_scale", 1.0)
            optimizer_type = getattr(config, "optimizer_type", "sgd")
            if backbone_lr_scale != 1.0:
                pg = _param_groups(model, config.learning_rate, backbone_lr_scale)
                base_lrs = [config.learning_rate * backbone_lr_scale, config.learning_rate]
            else:
                pg = model.parameters()
                base_lrs = [config.learning_rate]
            if optimizer_type == "adamw":
                optimizer = torch.optim.AdamW(pg, weight_decay=config.weight_decay)
            elif isinstance(pg, list):
                optimizer = torch.optim.SGD(pg, momentum=config.momentum, weight_decay=config.weight_decay)
            else:
                optimizer = torch.optim.SGD(pg, lr=config.learning_rate, momentum=config.momentum, weight_decay=config.weight_decay)
            if lr_schedule == "cosine":
                remaining = config.epochs - config.freeze_backbone_epochs
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=remaining, eta_min=config.learning_rate * 0.01
                )
            else:
                scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer, mode="min", factor=0.5, patience=3
                )
            warmup_epochs = 0

        if warmup_epochs > 0 and epoch <= warmup_epochs:
            for i, g in enumerate(optimizer.param_groups):
                g["lr"] = base_lrs[i] * (epoch / warmup_epochs)

        mixup_alpha = getattr(config, "mixup_alpha", 0.0)
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, optimizer, device, train=True, mixup_alpha=mixup_alpha
        )
        val_loss, val_acc = run_epoch(
            model, val_loader, criterion, None, device, train=False
        )
        if lr_schedule == "cosine":
            scheduler.step()
        else:
            scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)
        writer.add_scalar("Accuracy/train", train_acc, epoch)
        writer.add_scalar("Accuracy/val", val_acc, epoch)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            path = config.checkpoint_dir / "best.pt"
            torch.save(
                {"epoch": epoch, "model_state_dict": model.state_dict(), "val_acc": val_acc},
                path,
            )

        print(
            f"Epoch {epoch}/{config.epochs}  "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.2f}%  "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.2f}%  best_val_acc={best_val_acc:.2f}%"
        )

    writer.close()

    if _HAS_MPL and history["train_loss"]:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        epochs_range = range(1, len(history["train_loss"]) + 1)
        ax1.plot(epochs_range, history["train_loss"], label="Train")
        ax1.plot(epochs_range, history["val_loss"], label="Val")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.set_title("Training and validation loss")
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax2.plot(epochs_range, history["train_acc"], label="Train")
        ax2.plot(epochs_range, history["val_acc"], label="Val")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Accuracy (%)")
        ax2.set_title("Training and validation accuracy")
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(config.output_dir / "loss_curves.png", dpi=150, bbox_inches="tight")
        plt.close()

    return model
