"""Particionamento espacial 5-fold sem vazamento e Datasets PyTorch (Cubos 3D e Fatias 2D)."""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


Box3D = Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]


def fold_bounds(n: int, k_folds: int) -> List[Tuple[int, int]]:
    """Divide [0, n) em k faixas contíguas (ex.: 901 crosslines -> ~180 crosslines por fold)."""
    edges = np.linspace(0, n, k_folds + 1).round().astype(int)
    return [(int(edges[i]), int(edges[i + 1])) for i in range(k_folds)]


def regions_for_fold(shape: Sequence[int], axis: int, fold: int, k_folds: int) -> Tuple[List[Box3D], Box3D]:
    """
    Retorna (regiões_de_treino, região_de_validação).
    Os cubos de treino são amostrados estritamente dentro de cada bloco contíguo (antes ou depois
    da faixa de validação), garantindo ZERO vazamento espacial (data leakage) na fronteira.
    """
    lo, hi = fold_bounds(shape[axis], k_folds)[fold]

    def make_box(a: int, b: int) -> Box3D:
        r = [(0, int(s)) for s in shape]
        r[axis] = (int(a), int(b))
        return (r[0], r[1], r[2])

    train_boxes = [make_box(a, b) for a, b in ((0, lo), (hi, shape[axis])) if b - a > 0]
    val_box = make_box(lo, hi)
    return train_boxes, val_box


def axis_starts(length: int, size: int, stride: int) -> List[int]:
    """Origens de amostragem em janela deslizante ao longo de um eixo, alinhando o último cubo à borda."""
    if length <= size:
        return [0]
    starts = list(range(0, length - size + 1, stride))
    if starts[-1] + size < length:
        starts.append(length - size)
    return starts


def compute_train_stats(vol: np.ndarray, train_regions: Sequence[Box3D], step: int = 4) -> Tuple[float, float]:
    """Calcula média e desvio-padrão (z-score) usando exclusivamente as regiões de treino."""
    samples = []
    for reg in train_regions:
        s0, s1, s2 = [slice(lo, hi, step) for lo, hi in reg]
        samples.append(np.asarray(vol[s0, s1, s2], dtype=np.float64).ravel())
    concat = np.concatenate(samples)
    mean = float(concat.mean())
    std = float(concat.std())
    return mean, (std if std > 1e-8 else 1.0)


class Cube3DDataset(Dataset):
    """
    Dataset de sub-volumes 3D (`cube × cube × cube`) com mirror padding automático
    quando uma dimensão da faixa é menor que `cube` (protocolo Pham et al., 2026).
    """

    def __init__(
        self,
        vol_path: str,
        lab_path: str,
        regions: Sequence[Box3D],
        cube: int = 128,
        stride: int = 64,
        mean: float = 0.0,
        std: float = 1.0,
        label_offset: int = 1,
        augment: bool = False,
    ):
        self.vol_path = str(vol_path)
        self.lab_path = str(lab_path)
        self.regions = list(regions)
        self.cube = int(cube)
        self.stride = int(stride)
        self.mean = float(mean)
        self.std = float(std)
        self.label_offset = int(label_offset)
        self.augment = bool(augment)
        self._vol = None
        self._lab = None

        self.items: List[Tuple[int, int, int, int]] = []
        for r_idx, reg in enumerate(self.regions):
            grids = [axis_starts(hi - lo, self.cube, self.stride) for lo, hi in reg]
            for a in grids[0]:
                for b in grids[1]:
                    for c in grids[2]:
                        self.items.append((r_idx, a, b, c))

    def __len__(self) -> int:
        return len(self.items)

    def _ensure_open(self) -> None:
        if self._vol is None:
            self._vol = np.load(self.vol_path, mmap_mode="r")
            self._lab = np.load(self.lab_path, mmap_mode="r")

    def _read_cube(self, arr: np.ndarray, reg: Box3D, origin: Tuple[int, int, int]) -> Tuple[np.ndarray, List[int]]:
        slices = []
        pads = []
        valid_lens = []
        for (lo, hi), off in zip(reg, origin):
            a = lo + off
            b = min(a + self.cube, hi)
            valid_len = b - a
            slices.append(slice(a, b))
            pads.append((0, self.cube - valid_len))
            valid_lens.append(valid_len)

        block = np.asarray(arr[tuple(slices)])
        if any(p[1] > 0 for p in pads):
            block = np.pad(block, pads, mode="reflect")
        return block, valid_lens

    def __getitem__(self, idx: int):
        self._ensure_open()
        r_idx, o0, o1, o2 = self.items[idx]
        reg = self.regions[r_idx]
        origin = (o0, o1, o2)

        x_np, valid_lens = self._read_cube(self._vol, reg, origin)
        y_np, _ = self._read_cube(self._lab, reg, origin)

        x_np = (x_np.astype(np.float32) - self.mean) / self.std
        y_np = y_np.astype(np.int64) - self.label_offset

        if self.augment:
            # Flips horizontais aleatórios em inline (eixo 0) e crossline (eixo 1);
            # nunca inverte o eixo vertical de tempo/profundidade (lei da gravidade/estratigrafia).
            if np.random.rand() < 0.5:
                x_np = np.flip(x_np, axis=0)
                y_np = np.flip(y_np, axis=0)
            if np.random.rand() < 0.5:
                x_np = np.flip(x_np, axis=1)
                y_np = np.flip(y_np, axis=1)
            x_np = np.ascontiguousarray(x_np)
            y_np = np.ascontiguousarray(y_np)

        x_tensor = torch.from_numpy(x_np).unsqueeze(0)  # (1, D, H, W)
        y_tensor = torch.from_numpy(y_np)               # (D, H, W)
        meta = torch.tensor([r_idx, o0, o1, o2, *valid_lens], dtype=torch.int64)
        return x_tensor, y_tensor, meta


class Slice2DDataset(Dataset):
    """
    Dataset de seções sísmicas 2D (patches `patch_size × patch_size` extraídos de inlines)
    sobre as MESMAS regiões de treino/validação 5-fold do protocolo 3D, permitindo comparação
    justa entre abordagens 2D slice-by-slice e 3D volumétricas.
    """

    def __init__(
        self,
        vol_path: str,
        lab_path: str,
        regions: Sequence[Box3D],
        patch_size: int = 128,
        stride: int = 64,
        inline_step: int = 2,
        mean: float = 0.0,
        std: float = 1.0,
        label_offset: int = 1,
        augment: bool = False,
    ):
        self.vol_path = str(vol_path)
        self.lab_path = str(lab_path)
        self.regions = list(regions)
        self.patch = int(patch_size)
        self.stride = int(stride)
        self.mean = float(mean)
        self.std = float(std)
        self.label_offset = int(label_offset)
        self.augment = bool(augment)
        self._vol = None
        self._lab = None

        self.items: List[Tuple[int, int, int, int]] = []
        for r_idx, reg in enumerate(self.regions):
            (i_lo, i_hi), (x_lo, x_hi), (t_lo, t_hi) = reg
            x_starts = axis_starts(x_hi - x_lo, self.patch, self.stride)
            t_starts = axis_starts(t_hi - t_lo, self.patch, self.stride)
            for i_abs in range(i_lo, i_hi, max(1, inline_step)):
                for xo in x_starts:
                    for to in t_starts:
                        self.items.append((r_idx, i_abs, xo, to))

    def __len__(self) -> int:
        return len(self.items)

    def _ensure_open(self) -> None:
        if self._vol is None:
            self._vol = np.load(self.vol_path, mmap_mode="r")
            self._lab = np.load(self.lab_path, mmap_mode="r")

    def _read_patch2d(self, arr: np.ndarray, reg: Box3D, i_abs: int, xo: int, to: int) -> Tuple[np.ndarray, int, int]:
        _, (x_lo, x_hi), (t_lo, t_hi) = reg
        xa, xb = x_lo + xo, min(x_lo + xo + self.patch, x_hi)
        ta, tb = t_lo + to, min(t_lo + to + self.patch, t_hi)
        vx, vt = xb - xa, tb - ta
        patch = np.asarray(arr[i_abs, xa:xb, ta:tb])
        px, pt = self.patch - vx, self.patch - vt
        if px > 0 or pt > 0:
            patch = np.pad(patch, ((0, px), (0, pt)), mode="reflect")
        return patch, vx, vt

    def __getitem__(self, idx: int):
        self._ensure_open()
        r_idx, i_abs, xo, to = self.items[idx]
        reg = self.regions[r_idx]

        x_np, vx, vt = self._read_patch2d(self._vol, reg, i_abs, xo, to)
        y_np, _, _ = self._read_patch2d(self._lab, reg, i_abs, xo, to)

        x_np = (x_np.astype(np.float32) - self.mean) / self.std
        y_np = y_np.astype(np.int64) - self.label_offset

        if self.augment and np.random.rand() < 0.5:
            x_np = np.ascontiguousarray(np.flip(x_np, axis=0))
            y_np = np.ascontiguousarray(np.flip(y_np, axis=0))

        x_tensor = torch.from_numpy(x_np).unsqueeze(0)  # (1, X, T)
        y_tensor = torch.from_numpy(y_np)               # (X, T)
        meta = torch.tensor([r_idx, i_abs - reg[0][0], xo, to, vx, vt], dtype=torch.int64)
        return x_tensor, y_tensor, meta
