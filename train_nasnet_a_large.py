# สคริปต์สถาปัตยกรรมและจุดรันเทรน NASNet-A-Large (Stage 2A/2B)
import timm
import torch.nn as nn

MODEL_NAME = "nasnetalarge"
DISPLAY_NAME = "NASNet-A-Large"
NORM_STATS = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))


def build_model(num_classes: int = 4, pretrained: bool = True) -> nn.Module:
    # สร้าง NASNet-A-Large (timm, drop_rate=0.4) ปลดล็อกเฉพาะ cell_16/cell_17/last_linear/head
    model = timm.create_model("nasnetalarge", pretrained=pretrained, num_classes=num_classes, drop_rate=0.4)
    for name, p in model.named_parameters():
        p.requires_grad = name.startswith(("cell_16", "cell_17", "last_linear", "head"))
    return model


if __name__ == "__main__":
    from classifier_core import run_cli

    run_cli(default_models=[MODEL_NAME])
