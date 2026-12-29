# โมเดล Stage 2A/2B: ShuffleNetV2 x2.0
import torch.nn as nn
from torchvision import models

NORM_STATS = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


def build_model(num_classes: int = 4, pretrained: bool = True) -> nn.Module:
    m = models.shufflenet_v2_x2_0(weights=models.ShuffleNet_V2_X2_0_Weights.DEFAULT if pretrained else None)
    for n, p in m.named_parameters():
        p.requires_grad = n.startswith(("stage3.", "stage4.", "conv5."))
    m.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(m.fc.in_features, num_classes))
    return m


if __name__ == "__main__":
    from classifier_core import run_cli
    run_cli("shufflenet_v2")
