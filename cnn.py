"""
The JKX 20-day chart-image network (NOTEBOOK.md, E2, 2026-11-01).

Input: one-channel 64 x 60 image, float32 in [0, 1]. Three blocks of
(conv 5x3, padding (2, 1), leaky ReLU slope 0.01, max-pool 2x1) with 64 /
128 / 256 filters; flatten (256 x 8 x 60 = 122,880); dropout 0.5; one
linear layer to 2 logits. Xavier-uniform weights, zero biases. 861,570
parameters. Written by hand; no pretrained weights, nothing imported from a
model zoo.

JKXPaperNet (E2d, 2026-11-30) is the paper's 20-day network AS RECALLED,
not checked against the paper: the same three blocks with batch
normalisation after each convolution and a first convolution with stride
(3, 1), dilation (2, 1) and padding (12, 1), so the linear layer takes
256 x 3 x 60 = 46,080 inputs; 708,866 parameters. JKXNet above is the
project's record and differs in exactly those two things.
"""

from __future__ import annotations

import torch
import torch.nn as nn

IMG_H, IMG_W = 64, 60
FILTERS = (64, 128, 256)
KERNEL, PADDING = (5, 3), (2, 1)
POOL = (2, 1)
DROPOUT = 0.5
N_CLASSES = 2
EXPECTED_PARAMS = 861_570
PAPER_EXPECTED_PARAMS = 708_866
VOL_EXPECTED_PARAMS = 738_689     # JKXNet(n_out=1): 615,808 in the convolutions + 122,881 in the linear layer
PAPER_FIRST = dict(stride=(3, 1), dilation=(2, 1), padding=(12, 1))
PAPER_FLAT_ROWS = 3          # 64 -> 27 (first conv) -> 13 -> 6 -> 3 after the three pools


class JKXNet(nn.Module):
    def __init__(self, n_out: int = N_CLASSES) -> None:
        """n_out = 2 logits for direction (the record); 1 for the volatility regression (E5)."""
        super().__init__()
        layers: list[nn.Module] = []
        c_in = 1
        for c_out in FILTERS:
            layers += [nn.Conv2d(c_in, c_out, KERNEL, padding=PADDING),
                       nn.LeakyReLU(0.01),
                       nn.MaxPool2d(POOL)]
            c_in = c_out
        self.features = nn.Sequential(*layers)
        flat = FILTERS[-1] * (IMG_H // POOL[0] ** len(FILTERS)) * IMG_W
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(DROPOUT), nn.Linear(flat, n_out))
        self.apply(xavier_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, 1, 64, 60) float in [0, 1] -> (batch, n_out); 2 logits by default."""
        return self.head(self.features(x))


class JKXPaperNet(nn.Module):
    """The paper's 20-day network as recalled (see the module docstring); unverified."""

    def __init__(self) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        c_in = 1
        for i, c_out in enumerate(FILTERS):
            conv = (nn.Conv2d(c_in, c_out, KERNEL, **PAPER_FIRST) if i == 0
                    else nn.Conv2d(c_in, c_out, KERNEL, padding=PADDING))
            layers += [conv, nn.BatchNorm2d(c_out), nn.LeakyReLU(0.01), nn.MaxPool2d(POOL)]
            c_in = c_out
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(DROPOUT),
                                  nn.Linear(FILTERS[-1] * PAPER_FLAT_ROWS * IMG_W, N_CLASSES))
        self.apply(xavier_init)          # convolutions and the linear layer; batch-norm layers keep their defaults

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, 1, 64, 60) float in [0, 1] -> (batch, 2) logits."""
        return self.head(self.features(x))


def xavier_init(m: nn.Module) -> None:
    if isinstance(m, (nn.Conv2d, nn.Linear)):
        nn.init.xavier_uniform_(m.weight)
        nn.init.zeros_(m.bias)


def count_parameters(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


ARCHS = {"simple": (JKXNet, EXPECTED_PARAMS), "paper": (JKXPaperNet, PAPER_EXPECTED_PARAMS)}


def make_net(arch: str = "simple") -> nn.Module:
    return ARCHS[arch][0]()


if __name__ == "__main__":
    net = JKXNet()
    n = count_parameters(net)
    print(net)
    print(f"parameters: {n:,} (expected {EXPECTED_PARAMS:,}) -> {'OK' if n == EXPECTED_PARAMS else 'MISMATCH'}")
    n2 = count_parameters(JKXPaperNet())
    print(f"paper architecture as recalled: {n2:,} (expected {PAPER_EXPECTED_PARAMS:,}) -> {'OK' if n2 == PAPER_EXPECTED_PARAMS else 'MISMATCH'}")
