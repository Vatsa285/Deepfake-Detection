import torch
import torch.nn as nn

try:
    import timm
    HAS_TIMM = True
except:
    HAS_TIMM = False
    from torchvision import models


class DeepfakeNet(nn.Module):
    def __init__(self, backbone="tf_efficientnet_b2_ns", dropout=0.3):
        super().__init__()
        if HAS_TIMM:
            self.backbone = timm.create_model(backbone, pretrained=False,
                                              num_classes=0, global_pool="avg")
            feat_dim = self.backbone.num_features
        else:
            from torchvision import models
            m = models.resnet50(weights=None)
            feat_dim = m.fc.in_features
            m.fc = nn.Identity()
            self.backbone = m
        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(feat_dim, 1)
        )

    def forward(self, x):
        f = self.backbone(x)
        return self.head(f).squeeze(1)
