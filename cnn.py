"""
The JKX 20-day chart-image network (NOTEBOOK.md, E2, 2026-11-01).

Input: one-channel 64 x 60 image, float32 in [0, 1]. Three blocks of
(conv 5x3, padding (2, 1), leaky ReLU slope 0.01, max-pool 2x1) with 64 /
128 / 256 filters; flatten (256 x 8 x 60 = 122,880); dropout 0.5; one
linear layer to 2 logits. Xavier-uniform weights, zero biases. 861,570
parameters. Written by hand; no pretrained weights, nothing imported from a
model zoo.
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


class JKXNet(nn.Module):
    def __init__(self) -> None:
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
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(DROPOUT), nn.Linear(flat, N_CLASSES))
        self.apply(xavier_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, 1, 64, 60) float in [0, 1] -> (batch, 2) logits."""
        return self.head(self.features(x))


def xavier_init(m: nn.Module) -> None:
    if isinstance(m, (nn.Conv2d, nn.Linear)):
        nn.init.xavier_uniform_(m.weight)
        nn.init.zeros_(m.bias)


def count_parameters(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


if __name__ == "__main__":
    net = JKXNet()
    n = count_parameters(net)
    print(net)
    print(f"parameters: {n:,} (expected {EXPECTED_PARAMS:,}) -> {'OK' if n == EXPECTED_PARAMS else 'MISMATCH'}")
