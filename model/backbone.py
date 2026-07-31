import torch.nn as nn


def conv_block(in_c, out_c, pool=True):
    layers = [
        nn.Conv2d(in_c, out_c, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_c),
        nn.ReLU(inplace=True),
    ]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


class Backbone(nn.Module):
    """3-block conv backbone: 32 -> 64 -> 128 channels + global avg pool."""

    def __init__(self, channels=(32, 64, 128)):
        super().__init__()
        c1, c2, c3 = channels
        self.block1 = conv_block(3, c1)
        self.block2 = conv_block(c1, c2)
        self.block3 = conv_block(c2, c3, pool=False)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.out_channels = c3

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.pool(x)
        return x.flatten(1)
