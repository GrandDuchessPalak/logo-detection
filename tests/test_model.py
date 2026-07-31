import torch
from model import LogoDetector


def test_forward_shapes():
    model = LogoDetector()
    x = torch.randn(2, 3, 224, 224)
    cls_out, bbox_out = model(x)
    assert cls_out.shape == (2, 1)
    assert bbox_out.shape == (2, 4)
    assert torch.all((cls_out >= 0) & (cls_out <= 1))
