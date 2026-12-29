# โมเดล Stage 2A/2B: EfficientNet-B7
import torch.nn as nn
from torchvision import models

NORM_STATS = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


def build_model(num_classes: int = 4, pretrained: bool = True) -> nn.Module:
    m = models.efficientnet_b7(weights=models.EfficientNet_B7_Weights.DEFAULT if pretrained else None)
    for n, p in m.named_parameters():
        p.requires_grad = n.startswith(("features.7.", "features.8."))
    m.classifier = nn.Sequential(nn.Dropout(0.4), nn.Linear(m.classifier[1].in_features, num_classes))
    return m


if __name__ == "__main__":
    from classifier_core import run_cli
    run_cli("efficientnet_b7")
