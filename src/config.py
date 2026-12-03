"""Configuração centralizada e validação de hiperparâmetros dos pipelines."""

from __future__ import annotations

import json
import os
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional

# Garante fallback transparente caso alguma operação 3D secundária rode em Apple MPS
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch


FACIES_NAMES_F3 = [
    "Intervalo 1: acima de Shallow",
    "Intervalo 2: Shallow–FS8",
    "Intervalo 3: FS8–FS7",
    "Intervalo 4: FS7–Truncation",
    "Intervalo 5: Truncation–MFS4",
    "Intervalo 6: abaixo de MFS4",
]

# Benchmark oficial reportado por Pham et al. (arXiv:2608.14058, Tabela II-a, F3 Dataset)
PHAM_BENCHMARK_F3 = {
    "3D U-Net (Pham et al., 2026)": {
        "params_m": 2.51,
        "dice_per_class": [96.67, 88.02, 96.40, 88.09, 77.07, 79.06],
        "dice_avg": 87.69,
    },
    "SegMamba (Pham et al., 2026)": {
        "params_m": 67.36,
        "dice_per_class": [96.05, 75.94, 95.97, 80.29, 75.43, 81.57],
        "dice_avg": 84.21,
    },
    "UNETR (Pham et al., 2026)": {
        "params_m": 146.60,
        "dice_per_class": [93.08, 73.08, 95.40, 88.84, 75.80, 72.72],
        "dice_avg": 83.16,
    },
}


@dataclass
class ExperimentConfig:
    """Estrutura tipada de configuração para reprodutibilidade científica."""

    # Caminhos de dados
    zip_path: str = "../F3_Demo_2023.zip"
    volume_path: str = "data/processed/f3_seismic.npy"
    labels_path: str = "data/processed/f3_labels.npy"
    metadata_path: str = "data/processed/f3_metadata.json"

    # Parâmetros de domínio e protocolo 5-fold (Pham et al., 2026)
    num_classes: int = 6
    label_offset: int = 1        # Rótulos no .npy vão de 1..6 -> convertidos para 0..5
    split_axis: int = 1          # 1 = crossline (faixas contíguas sem vazamento espacial)
    folds: int = 5
    run_folds: Optional[List[int]] = field(default_factory=lambda: [0])

    # Geometria dos sub-volumes (3D) ou fatias (2D)
    cube: int = 128              # Sub-volume 128³ (ou 96³ para análise de sensibilidade)
    stride: int = 64             # Sobreposição de 50%
    slice_axis_2d: int = 0       # Para UNet2D: 0 = seções inline (crossline × tempo)

    # Arquitetura
    model: str = "unet3d"        # "unet3d" | "unet2d" | "unetr3d"
    base_channels: int = 16      # 16 -> 2.51M params exatos na UNet3D

    # Otimização e perda
    epochs: int = 20
    batch_size: int = 2
    eval_batch_size: int = 2
    optim: str = "adamw"         # "adam" | "adamw" | "sgd"
    lr: float = 1e-3
    weight_decay: float = 1e-4
    momentum: float = 0.9
    sched: str = "cosine"        # "none" | "cosine"
    loss: str = "dice_ce"        # "ce" | "dice" | "dice_ce"

    # Execução e hardware
    amp: bool = False
    augment: bool = True
    eval_every: int = 5          # 0 = avalia apenas na última época (protocolo estrito sem vazamento)
    num_workers: int = 0         # 0 é seguro e rápido com mmap em macOS / Linux
    limit_train_items: Optional[int] = None
    # Optional centred cube inside each held-out fold for short, reproducible smoke runs.
    # None keeps evaluation over the complete held-out region.
    eval_extent: Optional[int] = None
    eval_shape: Optional[List[int]] = None
    seed: int = 42
    device: str = "auto"         # "auto" -> cuda > mps > cpu
    out_dir: str = "outputs/runs/f3_unet3d"

    def to_dict(self) -> dict:
        return asdict(self)

    def save_json(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_json(cls, path: str | Path) -> "ExperimentConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        valid_keys = {k for k in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)


def resolve_device(requested: str = "auto") -> torch.device:
    """Seleciona automaticamente CUDA, Apple Metal (MPS) ou CPU."""
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_global_seed(seed: int) -> None:
    """Fixa sementes de Python, NumPy e PyTorch para reprodutibilidade."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
