# โมเดล Stage 2A/2B: NASNet-A-Large
import timm, torch.nn as nn

NORM_STATS = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))


def build_model(num_classes: int = 4, pretrained: bool = True) -> nn.Module:
    m = timm.create_model("nasnetalarge", pretrained=pretrained, num_classes=num_classes, drop_rate=0.4)
    for n, p in m.named_parameters():
        p.requires_grad = n.startswith(("cell_16", "cell_17", "last_linear", "head"))
    return m


if __name__ == "__main__":
    from classifier_core import run_cli
    run_cli("nasnetalarge")
