"""Funções de perda para segmentação multiclasse 2D/3D (Cross-Entropy, Soft Dice e Híbrida)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftDiceLoss(nn.Module):
    """Perda Soft Dice multiclasse diferenciável para tensores 2D `(B, C, H, W)` ou 3D `(B, C, D, H, W)`."""

    def __init__(self, n_classes: int, smooth: float = 1e-5):
        super().__init__()
        self.n_classes = n_classes
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=1)
        one_hot = F.one_hot(targets.clamp(0, self.n_classes - 1), num_classes=self.n_classes)
        # Move eixo de classes para dim=1: (B, ..., C) -> (B, C, ...)
        perm = [0, one_hot.ndim - 1] + list(range(1, one_hot.ndim - 1))
        one_hot = one_hot.permute(*perm).float()

        reduce_dims = (0,) + tuple(range(2, logits.ndim))
        inter = (probs * one_hot).sum(dim=reduce_dims)
        denom = probs.sum(dim=reduce_dims) + one_hot.sum(dim=reduce_dims)
        dice_per_class = (2.0 * inter + self.smooth) / (denom + self.smooth)
        return 1.0 - dice_per_class.mean()


class DiceCELoss(nn.Module):
    """Combinação balanceada Cross-Entropy + Soft Dice (mitiga desbalanceamento entre fácies)."""

    def __init__(self, n_classes: int, ce_weight: float = 0.5, dice_weight: float = 0.5):
        super().__init__()
        self.ce = nn.CrossEntropyLoss()
        self.dice = SoftDiceLoss(n_classes=n_classes)
        self.ce_w = ce_weight
        self.dice_w = dice_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.ce_w * self.ce(logits, targets) + self.dice_w * self.dice(logits, targets)


def build_loss(loss_name: str, n_classes: int) -> nn.Module:
    name = loss_name.lower()
    if name == "ce":
        return nn.CrossEntropyLoss()
    if name == "dice":
        return SoftDiceLoss(n_classes=n_classes)
    if name in ("dice_ce", "dicece"):
        return DiceCELoss(n_classes=n_classes)
    raise ValueError(f"Loss desconhecida: {loss_name}. Use 'ce', 'dice' ou 'dice_ce'.")
