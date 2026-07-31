import torch.nn as nn


class LogoLoss(nn.Module):
    """BCE (classification) + MSE (bbox), combined multi-task loss."""

    def __init__(self, bbox_weight=1.0):
        super().__init__()
        self.bce = nn.BCELoss()
        self.mse = nn.MSELoss()
        self.bbox_weight = bbox_weight

    def forward(self, pred_cls, pred_bbox, target_cls, target_bbox):
        cls_loss = self.bce(pred_cls, target_cls)
        bbox_loss = self.mse(pred_bbox, target_bbox)
        total = cls_loss + self.bbox_weight * bbox_loss
        return total, cls_loss.item(), bbox_loss.item()
