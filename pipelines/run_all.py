#!/usr/bin/env python3
"""
Orquestrador End-to-End do Projeto de Segmentação 3D de Fácies Sísmicas (F3).
Executa sequencialmente:
  1. Pipeline 01 (ETL): F3_Demo_2023.zip -> cubos .npy reais
  2. Pipeline 02 (EDA): Auditoria 5-fold e painel geofísico
  3. Pipeline 03 (Treino): 2D U-Net, 3D U-Net e 3D UNETR
  4. Pipeline 04 (Avaliação): Gráficos comparativos e tabela Markdown
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_step(cmd: list[str]) -> None:
    print("\n>>> Executando:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Executa todo o fluxo (ETL -> EDA -> Treino -> Avaliação).")
    parser.add_argument("--mode", choices=["quick", "full"], default="quick", help="'quick' (Mac MPS) ou 'full' (5-fold GPU).")
    args = parser.parse_args()

    py = sys.executable

    run_step([py, str(ROOT / "pipelines" / "01_extract_f3_data.py")])
    run_step([py, str(ROOT / "pipelines" / "02_eda_inspection.py")])

    if args.mode == "quick":
        base_cfg = str(ROOT / "configs" / "f3_quick_mps.json")
        run_step([py, str(ROOT / "pipelines" / "03_train_pipeline.py"), "--config", base_cfg, "--model", "unet2d", "--batch-size", "16", "--limit-train", "240", "--out-dir", "outputs/runs/f3_unet2d_mps"])
        run_step([py, str(ROOT / "pipelines" / "03_train_pipeline.py"), "--config", base_cfg, "--model", "unet3d", "--out-dir", "outputs/runs/f3_unet3d_mps"])
        run_step([py, str(ROOT / "pipelines" / "03_train_pipeline.py"), "--config", base_cfg, "--model", "unetr3d", "--out-dir", "outputs/runs/f3_unetr3d_mps"])
        run_step([
            py, str(ROOT / "pipelines" / "04_evaluate_compare.py"),
            "--runs",
            "2D_UNet=outputs/runs/f3_unet2d_mps",
            "3D_UNet=outputs/runs/f3_unet3d_mps",
            "3D_UNETR=outputs/runs/f3_unetr3d_mps",
        ])
    else:
        run_step([py, str(ROOT / "pipelines" / "03_train_pipeline.py"), "--config", str(ROOT / "configs" / "f3_unet2d.json")])
        run_step([py, str(ROOT / "pipelines" / "03_train_pipeline.py"), "--config", str(ROOT / "configs" / "f3_unet3d.json")])
        run_step([py, str(ROOT / "pipelines" / "03_train_pipeline.py"), "--config", str(ROOT / "configs" / "f3_unetr3d.json")])
        run_step([
            py, str(ROOT / "pipelines" / "04_evaluate_compare.py"),
            "--runs",
            "2D_UNet=outputs/runs/f3_unet2d_full",
            "3D_UNet=outputs/runs/f3_unet3d_full",
            "3D_UNETR=outputs/runs/f3_unetr3d_full",
        ])


if __name__ == "__main__":
    main()
