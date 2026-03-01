# Pneumonia Detection with ResNet-18

Binary classification of pediatric chest X-rays (Normal / Pneumonia) using two strategies: training from scratch and fine-tuning an ImageNet pre-trained model.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Dataset

Download [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/paultimothymooney/chest-xray-pneumonia) from Kaggle and place it at:

```
data/chest_xray/
  train/NORMAL/   train/PNEUMONIA/
  val/NORMAL/     val/PNEUMONIA/
  test/NORMAL/    test/PNEUMONIA/
```

## Train

**Task 1.1 – from scratch (SGD, 30 epochs)**
```bash
python scripts/train.py --task 1.1 --config configs/task1_1_scratch.yaml
```

**Task 1.2 – fine-tune ImageNet weights (AdamW, 40 epochs)**
```bash
python scripts/train.py --task 1.2 --config configs/task1_2_finetune.yaml
```

Checkpoints are saved to `checkpoints/<task>/best.pt`. View live training curves:
```bash
tensorboard --logdir runs
```

## Evaluate

```bash
python scripts/evaluate.py --task 1.1 --checkpoint checkpoints/task1_1_scratch/best.pt
python scripts/evaluate.py --task 1.2 --checkpoint checkpoints/task1_2_finetune/best.pt

# With test-time augmentation (horizontal flip average)
python scripts/evaluate.py --task 1.2 --checkpoint checkpoints/task1_2_finetune/best.pt --tta
```

Outputs written to `outputs/<task>/`:
- `test_results.txt` — overall and per-class accuracy
- `loss_curves.png` — training/validation loss and accuracy curves
- `failure_cases/failure_cases.png` — grid of misclassified images
- `failure_cases/failure_cases.txt` — full list of misclassified files

## Results

| Task | Overall | Normal | Pneumonia | Failures |
|------|---------|--------|-----------|----------|
| 1.1 (scratch) | 90.06% | 81.20% | 95.38% | 62 |
| **1.2 (fine-tune)** | **93.75%** | **85.90%** | **98.46%** | **39** |

