#!/usr/bin/env python3
"""
Pipeline 01 — Extração e Pré-processamento Geofísico (ETL)
Lê diretamente `F3_Demo_2023.zip` (SEG-Y real + 5 horizontes regionais) e gera:
  - data/processed/f3_seismic.npy   (601 × 901 × 255, float32)
  - data/processed/f3_labels.npy    (601 × 901 × 255, uint8, fácies 1..6)
  - data/processed/f3_metadata.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_etl import build_f3_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Extrai cubos 3D reais do levantamento F3 (SEG-Y + Horizontes).")
    parser.add_argument("--zip-path", type=str, default=str(ROOT.parent / "F3_Demo_2023.zip"))
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "data" / "processed"))
    parser.add_argument("--force", action="store_true", help="Re-extrai mesmo se os arquivos já existirem.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    meta = build_f3_dataset(
        zip_path=args.zip_path,
        out_seismic_path=out_dir / "f3_seismic.npy",
        out_labels_path=out_dir / "f3_labels.npy",
        out_meta_path=out_dir / "f3_metadata.json",
        force=args.force,
    )

    print("\n=== Resumo Volumétrico dos Intervalos do Bloco F3 ===")
    print(f"Shape 3D: {meta['shape']} | Janela TWT: {meta['segy_info']['twt_window_ms']} ms")
    for cls_id, info in meta["classes"].items():
        print(f"  [Classe {cls_id}] {info['name']:<42} -> {info['percentage']:>5.2f}%")


if __name__ == "__main__":
    main()
