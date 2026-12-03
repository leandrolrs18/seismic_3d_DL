#!/usr/bin/env python3
"""
Pipeline 04 — Avaliação Comparativa e Geração de Figuras (2D U-Net vs 3D U-Net vs 3D UNETR)
Consolida os arquivos `summary_results.json` e `val_sample_slices.npz` dos modelos treinados,
compara com o benchmark de Pham et al. (2026) e exporta gráficos e tabela Markdown.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import PHAM_BENCHMARK_F3
from src.visualization import plot_qualitative_comparison, plot_quantitative_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Compara execuções e gera gráficos qualitativos e quantitativos.")
    parser.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help="Pares Nome=PastaDeExecucao (ex: '2D_UNet=outputs/runs/f3_unet2d_mps' '3D_UNet=outputs/runs/f3_unet3d_mps')",
    )
    parser.add_argument("--fold", type=int, default=0, help="Fold usado nos cortes qualitativos.")
    parser.add_argument("--out-fig-dir", type=str, default=str(ROOT / "outputs" / "figures"))
    args = parser.parse_args()

    run_dirs = {}
    summaries = {}
    run_configs = {}
    for item in args.runs:
        label, rel_dir = item.split("=", 1)
        p = Path(rel_dir) if Path(rel_dir).is_absolute() else ROOT / rel_dir
        summ_path = p / "summary_results.json"
        if not summ_path.exists():
            print(f"[Aviso] Não encontrado: {summ_path}. Pulando {label}.")
            continue
        run_dirs[label] = p
        summaries[label] = json.loads(summ_path.read_text(encoding="utf-8"))
        cfg_path = p / "config.json"
        run_configs[label] = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}

    if not summaries:
        raise SystemExit("Nenhum resultado encontrado para comparar.")

    fig_dir = Path(args.out_fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    qual_png = fig_dir / "02_qualitative_2d_vs_3d.png"
    quant_png = fig_dir / "03_quantitative_comparison.png"

    plot_qualitative_comparison(run_dirs, fold=args.fold, out_png=qual_png)
    plot_quantitative_summary(summaries, out_png=quant_png)

    # Tabela comparativa consolidada (Markdown)
    lines = [
        "# Comparativo exploratório — intervalos sísmicos do Bloco F3\n",
        "> **Leitura cuidadosa:** métricas calculadas nos folds indicados abaixo; o tamanho do treino e o volume avaliado dependem da configuração registrada para cada execução. O piloto CPU atual usa um fold e amostras limitadas, portanto é diagnóstico, não uma estimativa estável de generalização nem comparação direta com a literatura. Os rótulos locais são intervalos derivados de horizontes, não fácies interpretadas.\n",
        "## 1. Experimentos Locais (Dados Reais F3_Demo_2023.zip)\n",
        "| Modelo | Parâmetros (M) | Dice Médio (%) | Acurácia Voxel (%) | Descontinuidade Inline (%) | I1 | I2 | I3 | I4 | I5 | I6 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for label, s in summaries.items():
        d = s["dice_per_class_mean_pct"]
        lines.append(
            f"| **{label}** | {s['parameters_millions']:.2f} | **{s['dice_overall_mean_pct']:.2f}** | "
            f"{s['voxel_accuracy_mean_pct']:.2f} | {s['inline_discontinuity_mean_pct']:.3f} | "
            + " | ".join(f"{v:.1f}" for v in d)
            + " |"
        )

    lines.append("\n### Configuração de cada execução\n")
    lines.append("| Modelo | Épocas | Patches de treino | Recorte avaliado (inline × crossline × tempo) | Folds |")
    lines.append("| :--- | ---: | ---: | :---: | :---: |")
    for label, cfg in run_configs.items():
        shape = cfg.get("eval_shape") or ([cfg["eval_extent"]] * 3 if cfg.get("eval_extent") else "faixa completa")
        if isinstance(shape, list):
            shape = " × ".join(str(v) for v in shape)
        train_n = cfg.get("limit_train_items") or "todos"
        lines.append(
            f"| {label} | {cfg.get('epochs', '—')} | {train_n} | {shape} | "
            f"{', '.join(str(v) for v in (cfg.get('run_folds') or range(cfg.get('folds', 5))))} |"
        )

    lines.append("\n## 2. Referência externa (outro protocolo; não comparar diretamente)\n")
    lines.append("Pham et al. (arXiv:2608.14058, Tabela II-a).\n")
    lines.append("| Modelo (Literatura F3 5-Fold) | Parâmetros (M) | Dice Médio (%) | C1 | C2 | C3 | C4 | C5 | C6 |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for name, b in PHAM_BENCHMARK_F3.items():
        lines.append(
            f"| {name} | {b['params_m']:.2f} | **{b['dice_avg']:.2f}** | "
            + " | ".join(f"{v:.2f}" for v in b["dice_per_class"])
            + " |"
        )

    report_md = fig_dir.parent / "comparativo_resultados.md"
    report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[Avaliação] Figura qualitativa salva em:  {qual_png}")
    print(f"[Avaliação] Figura quantitativa salva em: {quant_png}")
    print(f"[Avaliação] Tabela comparativa salva em:  {report_md}")


if __name__ == "__main__":
    main()
