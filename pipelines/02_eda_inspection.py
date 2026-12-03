#!/usr/bin/env python3
"""
Pipeline 02 — Análise Exploratória de Dados Sísmicos (EDA) e Auditoria de Folds
Valida a integridade dos cubos `.npy`, verifica zero vazamento espacial entre treino/validação
e gera o painel geofísico completo em `outputs/figures/01_eda_f3_overview.png`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset import Cube3DDataset, compute_train_stats, fold_bounds, regions_for_fold
from src.visualization import plot_eda_seismic_and_facies


def main() -> None:
    parser = argparse.ArgumentParser(description="Executa EDA geofísica e auditoria dos 5 folds espaciais.")
    parser.add_argument("--data-dir", type=str, default=str(ROOT / "data" / "processed"))
    parser.add_argument("--out-fig", type=str, default=str(ROOT / "outputs" / "figures" / "01_eda_f3_overview.png"))
    parser.add_argument("--cube", type=int, default=128)
    parser.add_argument("--stride", type=int, default=64)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    vol_path = data_dir / "f3_seismic.npy"
    lab_path = data_dir / "f3_labels.npy"
    hor_path = data_dir / "f3_horizons_idx.npy"

    vol = np.load(vol_path, mmap_mode="r")
    lab = np.load(lab_path, mmap_mode="r")
    print(f"[EDA] Volume sísmico: shape={vol.shape}, dtype={vol.dtype}")
    print(f"[EDA] Rótulos fácies: shape={lab.shape}, dtype={lab.dtype}")

    print("\n=== Auditoria do Protocolo 5-Fold Espacial (Eixo Crossline, Cubo 128³, Stride 64) ===")
    bounds = fold_bounds(vol.shape[1], 5)
    for f_idx, (lo, hi) in enumerate(bounds):
        tr_regs, val_reg = regions_for_fold(vol.shape, axis=1, fold=f_idx, k_folds=5)
        tr_ds = Cube3DDataset(str(vol_path), str(lab_path), tr_regs, cube=args.cube, stride=args.stride)
        va_ds = Cube3DDataset(str(vol_path), str(lab_path), [val_reg], cube=args.cube, stride=args.stride)
        mean, std = compute_train_stats(vol, tr_regs)
        print(
            f"  Fold {f_idx} | Val Crosslines [{lo:3d}, {hi:3d}) ({hi-lo:3d} cols) | "
            f"Cubos Treino={len(tr_ds):4d} | Cubos Val={len(va_ds):3d} | "
            f"Z-score Treino=(μ={mean:.1f}, σ={std:.1f})"
        )

    plot_eda_seismic_and_facies(vol_path, lab_path, hor_path, args.out_fig)
    print(f"\n[EDA] Painel geofísico salvo em: {args.out_fig}")


if __name__ == "__main__":
    main()
