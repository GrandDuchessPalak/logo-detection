import torch.nn as nn

from .backbone import Backbone
from .heads import ClassificationHead, BBoxHead


class LogoDetector(nn.Module):
    def __init__(self, backbone_channels=(32, 64, 128)):
        super().__init__()
        self.backbone = Backbone(backbone_channels)
        feat_dim = self.backbone.out_channels
        self.cls_head = ClassificationHead(feat_dim)
        self.bbox_head = BBoxHead(feat_dim)

    def forward(self, x):
        feats = self.backbone(x)
        return self.cls_head(feats), self.bbox_head(feats)
