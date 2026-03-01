from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class Config:
    data_root: Path = Path("data/chest_xray")
    output_dir: Path = Path("outputs")
    checkpoint_dir: Path = Path("checkpoints")
    log_dir: Path = Path("runs")

    num_classes: int = 2
    image_size: int = 224
    batch_size: int = 32
    num_workers: int = 4

    epochs: int = 30
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    momentum: float = 0.9

    pretrained: bool = False
    freeze_backbone_epochs: int = 0

    label_smoothing: float = 0.0
    lr_schedule: str = "plateau"
    warmup_epochs: int = 0
    backbone_lr_scale: float = 1.0

    use_class_weights: bool = False
    mixup_alpha: float = 0.0
    strong_aug: bool = False

    dropout: float = 0.0
    optimizer_type: str = "sgd"

    seed: int = 42
    device: str = "cuda"

    def __post_init__(self) -> None:
        self.data_root = Path(self.data_root)
        self.output_dir = Path(self.output_dir)
        self.checkpoint_dir = Path(self.checkpoint_dir)
        self.log_dir = Path(self.log_dir)

    @classmethod
    def from_yaml(cls, path: Path) -> "Config":
        import yaml
        with open(path) as f:
            d = yaml.safe_load(f)
        return cls(**d)

    def for_task(self, task_name: str) -> "Config":
        self.output_dir = self.output_dir / task_name
        self.checkpoint_dir = self.checkpoint_dir / task_name
        self.log_dir = self.log_dir / task_name
        return self
