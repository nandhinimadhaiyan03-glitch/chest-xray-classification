import torch
import torch.nn as nn

try:
    import timm
    _HAS_TIMM = True
except ImportError:
    from torchvision import models
    _HAS_TIMM = False

class EfficientNetClassifier(nn.Module):
    """EfficientNet classifier for chest X-ray disease classification."""

    def __init__(self, num_classes: int = 2, backbone: str = "efficientnet_b0", pretrained: bool = True):
        super().__init__()
        if _HAS_TIMM:
            self.model = timm.create_model(backbone, pretrained=pretrained, num_classes=num_classes)
        else:
            if backbone != "efficientnet_b0":
                raise ValueError("Only backbone 'efficientnet_b0' is supported without timm")
            self.model = models.efficientnet_b0(pretrained=pretrained)
            in_features = self.model.classifier[1].in_features
            self.model.classifier[1] = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


def get_classification_model(num_classes: int = 2, backbone: str = "efficientnet_b0", pretrained: bool = True) -> nn.Module:
    return EfficientNetClassifier(num_classes=num_classes, backbone=backbone, pretrained=pretrained)


if __name__ == "__main__":
    model = get_classification_model(num_classes=2)
    x = torch.randn(1, 3, 224, 224)
    out = model(x)
    print("Output shape:", out.shape)
