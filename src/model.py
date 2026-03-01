import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


def build_model(
    num_classes: int = 2,
    pretrained: bool = False,
    freeze_backbone: bool = False,
    dropout: float = 0.0,
) -> nn.Module:
    if pretrained:
        weights = ResNet18_Weights.IMAGENET1K_V1
        backbone = resnet18(weights=weights)
    else:
        backbone = resnet18(weights=None)

    in_features = backbone.fc.in_features
    if dropout > 0:
        backbone.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
    else:
        backbone.fc = nn.Linear(in_features, num_classes)

    if freeze_backbone:
        for param in backbone.parameters():
            param.requires_grad = False
        for param in backbone.fc.parameters():
            param.requires_grad = True

    return backbone
