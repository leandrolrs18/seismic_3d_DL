#!/usr/bin/env python3
"""
Pipeline 03 — Treinamento e Validação Cruzada Espacial (3D U-Net | 2D U-Net | 3D UNETR)

Exemplos de uso:
  # Treino completo 5-fold com 3D U-Net (protocolo Pham et al., 2026)
  python pipelines/03_train_pipeline.py --config configs/f3_unet3d.json

  # Treino rápido no Mac MPS com sobrescrita de parâmetros via CLI
  python pipelines/03_train_pipeline.py --config configs/f3_quick_mps.json --model unet3d --epochs 5
  python pipelines/03_train_pipeline.py --config configs/f3_quick_mps.json --model unet2d --epochs 5 --out-dir outputs/runs/f3_unet2d_mps
  python pipelines/03_train_pipeline.py --config configs/f3_quick_mps.json --model unetr3d --epochs 5 --out-dir outputs/runs/f3_unetr3d_mps
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import ExperimentConfig
from src.trainer import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Executa pipeline de treinamento e validação espacial.")
    parser.add_argument("--config", type=str, required=True, help="Caminho para JSON de configuração.")
    parser.add_argument("--model", type=str, default=None, choices=["unet3d", "unet2d", "unetr3d"])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--cube", type=int, default=None)
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--loss", type=str, default=None, choices=["ce", "dice", "dice_ce"])
    parser.add_argument("--limit-train", type=int, default=None)
    parser.add_argument("--eval-extent", type=int, default=None, help="Avalia um recorte cúbico central dentro da faixa de validação.")
    parser.add_argument("--eval-shape", type=int, nargs=3, default=None, metavar=("INLINE", "CROSSLINE", "TEMPO"), help="Limita a avaliação a um recorte central com esta forma.")
    parser.add_argument("--folds", type=int, nargs="+", default=None, help="Ex: --folds 0 ou --folds 0 1 2 3 4")
    parser.add_argument("--out-dir", type=str, default=None)
    args = parser.parse_args()

    cfg = ExperimentConfig.from_json(args.config)
    # Normaliza caminhos relativos em relação à raiz do projeto
    if not Path(cfg.volume_path).is_absolute():
        cfg.volume_path = str(ROOT / cfg.volume_path)
    if not Path(cfg.labels_path).is_absolute():
        cfg.labels_path = str(ROOT / cfg.labels_path)
    if not Path(cfg.out_dir).is_absolute():
        cfg.out_dir = str(ROOT / cfg.out_dir)

    if args.model is not None:
        cfg.model = args.model
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.cube is not None:
        cfg.cube = args.cube
    if args.stride is not None:
        cfg.stride = args.stride
    if args.lr is not None:
        cfg.lr = args.lr
    if args.loss is not None:
        cfg.loss = args.loss
    if args.limit_train is not None:
        cfg.limit_train_items = args.limit_train
    if args.eval_extent is not None:
        cfg.eval_extent = args.eval_extent
    if args.eval_shape is not None:
        cfg.eval_shape = args.eval_shape
    if args.folds is not None:
        cfg.run_folds = args.folds
    if args.out_dir is not None:
        cfg.out_dir = str(Path(args.out_dir) if Path(args.out_dir).is_absolute() else ROOT / args.out_dir)

    summary = run_experiment(cfg)

    print("\n" + "=" * 72)
    print(f"RESUMO FINAL — {summary['model'].upper()} ({summary['parameters_millions']:.2f}M parâmetros)")
    print("=" * 72)
    print(f"{'Classe':<12}{'Dice Médio (%)':>16}{'± Desvio (%)':>16}")
    for i, (m, s) in enumerate(zip(summary["dice_per_class_mean_pct"], summary["dice_per_class_std_pct"]), start=1):
        print(f"Intervalo {i:<3}{m:>16.2f}{s:>16.2f}")
    print("-" * 72)
    print(
        f"Média Global: {summary['dice_overall_mean_pct']:.2f} ± {summary['dice_overall_std_pct']:.2f}% | "
        f"Acurácia Voxel: {summary['voxel_accuracy_mean_pct']:.2f}% | "
        f"Descontinuidade Inline: {summary['inline_discontinuity_mean_pct']:.3f}%"
    )
    print("=" * 72)


if __name__ == "__main__":
    main()
