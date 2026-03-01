from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, confusion_matrix
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    class_names: list[str],
    use_tta: bool = False,
) -> tuple[float, dict[str, float], list]:
    model.eval()
    all_preds = []
    all_labels = []
    failure_cases = []

    with torch.no_grad():
        for inputs, targets, paths in loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            if use_tta:
                inputs_flip = torch.flip(inputs, dims=[-1])
                outputs_flip = model(inputs_flip)
                outputs = (outputs + outputs_flip) * 0.5
            preds = outputs.argmax(dim=1).cpu()
            all_preds.extend(preds.tolist())
            all_labels.extend(targets.tolist())
            for i in range(inputs.size(0)):
                if preds[i].item() != targets[i].item():
                    failure_cases.append({
                        "path": paths[i],
                        "true": targets[i].item(),
                        "pred": preds[i].item(),
                        "true_label": class_names[targets[i].item()],
                        "pred_label": class_names[preds[i].item()],
                    })

    acc = 100.0 * accuracy_score(all_labels, all_preds)
    cm = confusion_matrix(all_labels, all_preds)

    per_class_acc = {}
    for i, name in enumerate(class_names):
        if cm[i].sum() > 0:
            per_class_acc[name] = 100.0 * cm[i, i] / cm[i].sum()
        else:
            per_class_acc[name] = 0.0

    return acc, per_class_acc, failure_cases


def save_failure_cases(
    failure_cases: list,
    output_dir: Path,
    max_display: int = 16,
    image_size: int = 224,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    to_show = failure_cases[:max_display]
    n = len(to_show)
    if n == 0:
        return
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3 * rows))
    axes = axes.flatten() if n > 1 else [axes]
    for idx, case in enumerate(to_show):
        ax = axes[idx]
        img = Image.open(case["path"]).convert("RGB")
        ax.imshow(img)
        ax.set_title(f"True: {case['true_label']} → Pred: {case['pred_label']}")
        ax.axis("off")
    for idx in range(n, len(axes)):
        axes[idx].axis("off")
    plt.tight_layout()
    plt.savefig(output_dir / "failure_cases.png", dpi=120, bbox_inches="tight")
    plt.close()

    with open(output_dir / "failure_cases.txt", "w") as f:
        for case in failure_cases:
            f.write(f"{case['path']}\tTrue: {case['true_label']}\tPred: {case['pred_label']}\n")
