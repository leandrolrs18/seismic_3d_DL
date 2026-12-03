#!/usr/bin/env python3
"""Treina a U-Net 3D no F3 com limite rígido de 40 minutos (CPU ou GPU detectada)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--budget-minutes", type=float, default=40.0)
    parser.add_argument("--train-items", type=int, default=240)
    parser.add_argument("--epochs", type=int, default=55)
    parser.add_argument("--base-channels", type=int, default=8)
    args = parser.parse_args()

    deadline = time.monotonic() + args.budget_minutes * 60
    reserve = 105.0  # serialização do checkpoint, métricas e margem de segurança
    cfg_path = ROOT / "configs" / "f3_local_40min_unet3d.json"
    cfg = json.loads((ROOT / "configs" / "f3_unet3d.json").read_text(encoding="utf-8"))
    cfg.update(
        {
            "model": "unet3d",
            "device": "auto",
            "base_channels": args.base_channels,
            "epochs": args.epochs,
            "batch_size": 1,
            "eval_batch_size": 1,
            "cube": 32,
            "stride": 32,
            "folds": 5,
            "run_folds": [0],
            "limit_train_items": args.train_items,
            "amp": False,
            "augment": True,
            "eval_every": 0,
            "num_workers": 0,
            "seed": 42,
            "out_dir": "outputs/runs/local_40min_unet3d",
        }
    )
    cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    training_timeout = max(1, int(deadline - time.monotonic() - reserve))
    print(
        f"[Início] U-Net 3D | {args.epochs} épocas × até {args.train_items} cubos 32³ | "
        f"base={args.base_channels} | fold espacial 0 | limite global {args.budget_minutes:g} min | "
        f"treino até {training_timeout // 60} min | CPU/GPU: auto",
        flush=True,
    )
    command = [
        sys.executable,
        "-u",
        str(ROOT / "pipelines" / "03_train_pipeline.py"),
        "--config",
        str(cfg_path),
    ]
    try:
        subprocess.run(command, cwd=ROOT, check=True, timeout=training_timeout)
    except subprocess.TimeoutExpired:
        print("[Tempo] O treino atingiu o limite alocado; encerrando sem iniciar outra execução.", flush=True)
        return 124
    except subprocess.CalledProcessError as exc:
        print(f"[Falha] O pipeline encerrou com código {exc.returncode}.", flush=True)
        return exc.returncode

    elapsed = args.budget_minutes * 60 - (deadline - time.monotonic())
    summary = ROOT / cfg["out_dir"] / "summary_results.json"
    if summary.exists():
        result = json.loads(summary.read_text(encoding="utf-8"))
        execution = {
            "budget_minutes": args.budget_minutes,
            "elapsed_minutes": round(elapsed / 60, 2),
            "clock": "time.monotonic in run_40min_best.py",
            "model": cfg["model"],
            "config": str(cfg_path.relative_to(ROOT)),
            "metrics": {
                "dice_macro_pct": result["dice_overall_mean_pct"],
                "voxel_accuracy_pct": result["voxel_accuracy_mean_pct"],
            },
        }
        execution_path = summary.parent / "execution_summary.json"
        execution_path.write_text(json.dumps(execution, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(
            f"[Resultado] Dice macro={result['dice_overall_mean_pct']:.2f}% | "
            f"acurácia voxel={result['voxel_accuracy_mean_pct']:.2f}% | "
            f"tempo={elapsed / 60:.1f} min | saídas={summary.parent}",
            flush=True,
        )
    else:
        print("[Aviso] Treino terminou, mas não encontrei summary_results.json.", flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
