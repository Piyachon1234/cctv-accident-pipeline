# สคริปต์สถาปัตยกรรมและจุดรันเทรน EfficientNet-B7 (Stage 2A/2B)
import torch.nn as nn
from torchvision import models

MODEL_NAME = "efficientnet_b7"
DISPLAY_NAME = "EfficientNet-B7"
NORM_STATS = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


def build_model(num_classes: int = 4, pretrained: bool = True) -> nn.Module:
    # สร้าง EfficientNet-B7 แช่แข็งส่วนต้น ปลดล็อก features[7:] (features.7, features.8) และหัว Dropout(0.4)
    weights = models.EfficientNet_B7_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b7(weights=weights)
    for p in model.parameters():
        p.requires_grad = False
    for layer in list(model.features)[7:]:
        for p in layer.parameters():
            p.requires_grad = True
    model.classifier = nn.Sequential(nn.Dropout(0.4), nn.Linear(model.classifier[1].in_features, num_classes))
    return model


if __name__ == "__main__":
    from classifier_core import run_cli

    run_cli(default_models=[MODEL_NAME])
