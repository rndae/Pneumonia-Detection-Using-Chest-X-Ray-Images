#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import Config
from src.dataset import get_dataloaders
from src.model import build_model
from src.evaluate import evaluate, save_failure_cases


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--task", choices=["1.1", "1.2"], required=True)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-failures", type=int, default=16)
    parser.add_argument("--tta", action="store_true", help="Test-time augmentation (horizontal flip average)")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    data_root = (args.data_root or project_root / "data" / "chest_xray").resolve()
    if not data_root.is_dir():
        raise SystemExit(f"Data root not found: {data_root}")

    task_name = "task1_1_scratch" if args.task == "1.1" else "task1_2_finetune"
    out_dir = (args.output_dir or project_root / "outputs" / task_name / "failure_cases").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, _, test_loader = get_dataloaders(
        data_root,
        image_size=224,
        batch_size=args.batch_size,
        num_workers=4,
    )
    class_names = ["NORMAL", "PNEUMONIA"]

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = (project_root / args.checkpoint).resolve()
    else:
        checkpoint_path = checkpoint_path.resolve()
    if not checkpoint_path.exists():
        raise SystemExit(f"Checkpoint not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location="cpu")
    state = ckpt.get("model_state_dict", ckpt)
    # Detect dropout head: checkpoint has fc.1.weight instead of fc.weight
    has_dropout_head = any("fc.1.weight" in k for k in state.keys())
    model = build_model(num_classes=2, pretrained=False, dropout=0.3 if has_dropout_head else 0.0)
    model.load_state_dict(state)
    model = model.to(device)

    acc, per_class_acc, failure_cases = evaluate(
        model, test_loader, device, class_names, use_tta=args.tta
    )

    print(f"\nTest accuracy: {acc:.2f}%")
    for name, a in per_class_acc.items():
        print(f"  {name}: {a:.2f}%")
    print(f"Failure cases: {len(failure_cases)}")

    results_file = out_dir.parent / "test_results.txt"
    with open(results_file, "w") as f:
        f.write(f"Task: {task_name}\n")
        f.write(f"Overall test accuracy: {acc:.2f}%\n")
        for name, a in per_class_acc.items():
            f.write(f"  {name}: {a:.2f}%\n")
        f.write(f"Number of misclassified (failure cases): {len(failure_cases)}\n")
    print(f"Test results written to {results_file}")

    save_failure_cases(
        failure_cases,
        out_dir,
        max_display=args.max_failures,
    )
    print(f"Failure cases saved to {out_dir}")


if __name__ == "__main__":
    main()
