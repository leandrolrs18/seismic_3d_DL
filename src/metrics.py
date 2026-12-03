"""Métricas volumétricas 3D: recomposição por sobreposição (stitching), Dice, IoU e descontinuidade inter-fatias."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .dataset import Cube3DDataset, Slice2DDataset


class DiceAccumulator:
    """Acumula matriz de confusão exata em blocos para volumes 3D arbitrários."""

    def __init__(self, n_classes: int):
        self.n = int(n_classes)
        self.conf = np.zeros((self.n, self.n), dtype=np.int64)

    def update(self, pred: np.ndarray, gt: np.ndarray, slab: int = 32) -> None:
        for a in range(0, pred.shape[0], slab):
            p = pred[a : a + slab].ravel().astype(np.int64)
            g = gt[a : a + slab].ravel().astype(np.int64)
            valid = (g >= 0) & (g < self.n) & (p >= 0) & (p < self.n)
            if valid.any():
                c = np.bincount(g[valid] * self.n + p[valid], minlength=self.n * self.n)
                self.conf += c.reshape(self.n, self.n)

    def dice_per_class(self) -> np.ndarray:
        diag = np.diag(self.conf).astype(np.float64)
        denom = (self.conf.sum(axis=1) + self.conf.sum(axis=0)).astype(np.float64)
        out = np.full(self.n, np.nan, dtype=np.float64)
        ok = denom > 0
        out[ok] = 2.0 * diag[ok] / denom[ok]
        return out

    def iou_per_class(self) -> np.ndarray:
        diag = np.diag(self.conf).astype(np.float64)
        union = (self.conf.sum(axis=1) + self.conf.sum(axis=0) - diag).astype(np.float64)
        out = np.full(self.n, np.nan, dtype=np.float64)
        ok = union > 0
        out[ok] = diag[ok] / union[ok]
        return out

    def pixel_accuracy(self) -> float:
        total = self.conf.sum()
        return float(np.diag(self.conf).sum() / total) if total > 0 else 0.0


def inter_slice_discontinuity_rate(vol_labels: np.ndarray, axis: int = 0) -> float:
    """
    Mede a taxa de variação abrupta entre fatias adjacentes ao longo de `axis` (ex.: entre inlines
    vizinhas). Modelos 2D slice-by-slice costumam apresentar maior serrilhamento lateral do que
    modelos volumétricos 3D.
    """
    a = np.take(vol_labels, range(0, vol_labels.shape[axis] - 1), axis=axis)
    b = np.take(vol_labels, range(1, vol_labels.shape[axis]), axis=axis)
    return float((a != b).mean())


@torch.no_grad()
def evaluate_3d_volume(
    model: nn.Module,
    ds: Cube3DDataset,
    device: torch.device,
    n_classes: int,
    batch_size: int = 2,
    num_workers: int = 0,
    return_sample_slices: bool = False,
) -> Tuple[Dict[str, object], Optional[Dict[str, np.ndarray]]]:
    """
    Recompõe o volume inteiro da faixa de validação somando as probabilidades softmax
    nas regiões sobrepostas dos cubos 3D (protocolo Pham et al., 2026) e calcula métricas exatas.
    """
    reg = ds.regions[0]
    shape = tuple(hi - lo for lo, hi in reg)
    prob_acc = np.zeros((n_classes, *shape), dtype=np.float32)

    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    model.eval()

    for x, _, meta in loader:
        x = x.to(device)
        logits = model(x)
        probs = F.softmax(logits, dim=1).cpu().numpy()

        for b_idx in range(probs.shape[0]):
            _, o0, o1, o2, l0, l1, l2 = meta[b_idx].tolist()
            prob_acc[:, o0 : o0 + l0, o1 : o1 + l1, o2 : o2 + l2] += probs[b_idx, :, :l0, :l1, :l2]

    pred_vol = prob_acc.argmax(axis=0).astype(np.uint8)
    del prob_acc

    lab_mmap = np.load(ds.lab_path, mmap_mode="r")
    s0, s1, s2 = [slice(lo, hi) for lo, hi in reg]
    gt_vol = (np.asarray(lab_mmap[s0, s1, s2], dtype=np.int64) - ds.label_offset).astype(np.uint8)

    acc = DiceAccumulator(n_classes)
    acc.update(pred_vol, gt_vol)
    dice_arr = acc.dice_per_class()
    iou_arr = acc.iou_per_class()

    metrics = {
        "dice_per_class": [round(float(v), 6) for v in dice_arr],
        "dice_mean": round(float(np.nanmean(dice_arr)), 6),
        "iou_per_class": [round(float(v), 6) for v in iou_arr],
        "iou_mean": round(float(np.nanmean(iou_arr)), 6),
        "voxel_accuracy": round(acc.pixel_accuracy(), 6),
        "inline_discontinuity": round(inter_slice_discontinuity_rate(pred_vol, axis=0), 6),
        "gt_inline_discontinuity": round(inter_slice_discontinuity_rate(gt_vol, axis=0), 6),
        "confusion_matrix": acc.conf.tolist(),
    }

    slices_dict = None
    if return_sample_slices:
        vol_mmap = np.load(ds.vol_path, mmap_mode="r")
        seis_vol = np.asarray(vol_mmap[s0, s1, s2], dtype=np.float32)
        mid_i = shape[0] // 2
        mid_x = shape[1] // 2
        mid_t = shape[2] // 2
        slices_dict = {
            "inline_seis": seis_vol[mid_i],
            "inline_gt": gt_vol[mid_i],
            "inline_pred": pred_vol[mid_i],
            "xline_seis": seis_vol[:, mid_x, :],
            "xline_gt": gt_vol[:, mid_x, :],
            "xline_pred": pred_vol[:, mid_x, :],
            "tslice_seis": seis_vol[:, :, mid_t],
            "tslice_gt": gt_vol[:, :, mid_t],
            "tslice_pred": pred_vol[:, :, mid_t],
        }

    return metrics, slices_dict


@torch.no_grad()
def evaluate_2d_volume(
    model: nn.Module,
    val_region: Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]],
    vol_path: str,
    lab_path: str,
    mean: float,
    std: float,
    label_offset: int,
    patch_size: int,
    stride: int,
    device: torch.device,
    n_classes: int,
    batch_size: int = 8,
    return_sample_slices: bool = False,
) -> Tuple[Dict[str, object], Optional[Dict[str, np.ndarray]]]:
    """
    Avalia um modelo 2D (UNet2D) reconstruindo TODAS as inlines da mesma faixa 3D de validação
    para calcular o Dice volumétrico 3D exato e comparar diretamente com a 3D U-Net.
    """
    ds_val = Slice2DDataset(
        vol_path=vol_path,
        lab_path=lab_path,
        regions=[val_region],
        patch_size=patch_size,
        stride=stride,
        inline_step=1,  # Avalia 100% das inlines da faixa de validação
        mean=mean,
        std=std,
        label_offset=label_offset,
        augment=False,
    )
    shape = tuple(hi - lo for lo, hi in val_region)
    prob_acc = np.zeros((n_classes, *shape), dtype=np.float32)

    loader = DataLoader(ds_val, batch_size=batch_size, shuffle=False, num_workers=0)
    model.eval()
    for x, _, meta in loader:
        x = x.to(device)
        probs = F.softmax(model(x), dim=1).cpu().numpy()
        for b_idx in range(probs.shape[0]):
            _, i_rel, xo, to, vx, vt = meta[b_idx].tolist()
            prob_acc[:, i_rel, xo : xo + vx, to : to + vt] += probs[b_idx, :, :vx, :vt]

    pred_vol = prob_acc.argmax(axis=0).astype(np.uint8)
    del prob_acc

    lab_mmap = np.load(lab_path, mmap_mode="r")
    s0, s1, s2 = [slice(lo, hi) for lo, hi in val_region]
    gt_vol = (np.asarray(lab_mmap[s0, s1, s2], dtype=np.int64) - label_offset).astype(np.uint8)

    acc = DiceAccumulator(n_classes)
    acc.update(pred_vol, gt_vol)
    dice_arr = acc.dice_per_class()
    iou_arr = acc.iou_per_class()

    metrics = {
        "dice_per_class": [round(float(v), 6) for v in dice_arr],
        "dice_mean": round(float(np.nanmean(dice_arr)), 6),
        "iou_per_class": [round(float(v), 6) for v in iou_arr],
        "iou_mean": round(float(np.nanmean(iou_arr)), 6),
        "voxel_accuracy": round(acc.pixel_accuracy(), 6),
        "inline_discontinuity": round(inter_slice_discontinuity_rate(pred_vol, axis=0), 6),
        "gt_inline_discontinuity": round(inter_slice_discontinuity_rate(gt_vol, axis=0), 6),
        "confusion_matrix": acc.conf.tolist(),
    }

    slices_dict = None
    if return_sample_slices:
        vol_mmap = np.load(vol_path, mmap_mode="r")
        seis_vol = np.asarray(vol_mmap[s0, s1, s2], dtype=np.float32)
        mid_i, mid_x, mid_t = shape[0] // 2, shape[1] // 2, shape[2] // 2
        slices_dict = {
            "inline_seis": seis_vol[mid_i],
            "inline_gt": gt_vol[mid_i],
            "inline_pred": pred_vol[mid_i],
            "xline_seis": seis_vol[:, mid_x, :],
            "xline_gt": gt_vol[:, mid_x, :],
            "xline_pred": pred_vol[:, mid_x, :],
            "tslice_seis": seis_vol[:, :, mid_t],
            "tslice_gt": gt_vol[:, :, mid_t],
            "tslice_pred": pred_vol[:, :, mid_t],
        }

    return metrics, slices_dict
