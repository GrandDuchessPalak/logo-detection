import torch


def accuracy(pred_cls, target_cls, threshold=0.5):
    preds = (pred_cls >= threshold).float()
    return (preds == target_cls).float().mean().item()


def iou(pred_bbox, target_bbox, eps=1e-7):
    x1 = torch.max(pred_bbox[:, 0], target_bbox[:, 0])
    y1 = torch.max(pred_bbox[:, 1], target_bbox[:, 1])
    x2 = torch.min(pred_bbox[:, 2], target_bbox[:, 2])
    y2 = torch.min(pred_bbox[:, 3], target_bbox[:, 3])

    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    area_p = (pred_bbox[:, 2] - pred_bbox[:, 0]).clamp(min=0) * (pred_bbox[:, 3] - pred_bbox[:, 1]).clamp(min=0)
    area_t = (target_bbox[:, 2] - target_bbox[:, 0]).clamp(min=0) * (target_bbox[:, 3] - target_bbox[:, 1]).clamp(min=0)
    union = area_p + area_t - inter + eps
    return (inter / union).mean().item()
