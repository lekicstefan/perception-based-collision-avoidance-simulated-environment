import torch
from torch import Tensor, nn


class SignNet(nn.Module):
    """Tells which sign is in a square crop (3 x px x px, values 0 to 1, px a multiple of 16), or that there is none."""

    def __init__(self, classes: int):
        super().__init__()
        self.features = nn.Sequential(_block(3, 16, 1), _block(16, 32, 2), _block(32, 64, 2), _block(64, 96, 2))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(96, classes))

    def forward(self, x: Tensor) -> Tensor:
        return self.head(self.features(x))

    def heatmap(self, x: Tensor) -> Tensor:
        """Shape (batch, classes, h, w): how much each place of the picture speaks for each class. The class scores are the average of this
        (plus a fixed bias), so the brightest place for a class is where the network sees it."""
        return torch.einsum("ck,bkhw->bchw", self.head[3].weight, self.features(x))


def _block(c_in: int, c_out: int, convs: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(convs):
        layers += [nn.Conv2d(c_in if i == 0 else c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True)]
    return nn.Sequential(*layers, nn.MaxPool2d(2))