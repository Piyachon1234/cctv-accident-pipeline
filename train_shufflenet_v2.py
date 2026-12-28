# สคริปต์สถาปัตยกรรมและจุดรันเทรน ShuffleNetV2 x2.0 (Stage 2A/2B)
import torch.nn as nn
from torchvision import models

MODEL_NAME, DISPLAY_NAME = "shufflenet_v2", "ShuffleNetV2"
NORM_STATS = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


def build_model(num_classes: int = 4, pretrained: bool = True) -> nn.Module:
    # แช่แข็งเลเยอร์ต้น ปลดล็อก stage3/stage4/conv5 และหัว Dropout(0.4)
    weights = models.ShuffleNet_V2_X2_0_Weights.DEFAULT if pretrained else None
    model = models.shufflenet_v2_x2_0(weights=weights)
    for name, p in model.named_parameters():
        p.requires_grad = name.startswith(("stage3.", "stage4.", "conv5."))
    model.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(model.fc.in_features, num_classes))
    return model


if __name__ == "__main__":
    from classifier_core import run_cli
    run_cli(default_models=[MODEL_NAME])
