"""Geração de painéis geofísicos e gráficos comparativos para relatório e apresentação."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplcfg")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import matplotlib.patches as mpatches
import numpy as np

from .config import FACIES_NAMES_F3, PHAM_BENCHMARK_F3
from .dataset import fold_bounds


# Paleta geológica distinta e intuitiva para as 6 fácies estratigráficas
FACIES_COLORS = [
    "#f4d03f",  # 1: Amarelo areia (Marinho Raso Superior)
    "#e67e22",  # 2: Laranja terracota (Plio-Pleistoceno)
    "#2ecc71",  # 3: Verde esmeralda (Topo Delta Eridanos)
    "#1abc9c",  # 4: Turquesa (Cunha Progradante Superior)
    "#3498db",  # 5: Azul oceano (Clinoformas / Foresets)
    "#8e44ad",  # 6: Roxo profundo (Marinho Profundo Pré-Deltaico)
]
FACIES_CMAP = ListedColormap(FACIES_COLORS)


def plot_eda_seismic_and_facies(
    vol_path: str | Path,
    lab_path: str | Path,
    horizons_idx_path: Optional[str | Path],
    out_png: str | Path,
) -> None:
    """Plota seções ortogonais (Inline, Crossline, Time-Slice) e distribuição das 6 fácies reais do F3."""
    vol = np.load(vol_path, mmap_mode="r")
    lab = np.load(lab_path, mmap_mode="r")
    ni, nx, nt = vol.shape
    mid_i, mid_x, mid_t = ni // 2, nx // 2, nt // 2

    vmin, vmax = np.percentile(vol[::4, ::4, ::4], [2, 98])
    horizons = np.load(horizons_idx_path) if (horizons_idx_path and Path(horizons_idx_path).exists()) else None

    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.1, 1.0], hspace=0.32, wspace=0.25)

    # 1. Inline Amplitude + Horizontes
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.imshow(np.asarray(vol[mid_i]).T, cmap="seismic", vmin=vmin, vmax=vmax, aspect="auto")
    if horizons is not None:
        h_names = ["Shallow", "FS8", "FS7", "Truncation", "MFS4"]
        for h_i, h_n in enumerate(h_names):
            ax0.plot(np.arange(nx), horizons[h_i, mid_i, :], lw=1.3, label=h_n)
        ax0.legend(loc="lower right", fontsize=7.5, framealpha=0.85)
    ax0.set_title(f"Sísmica Real F3 — Inline {mid_i + 100} + Horizontes", fontweight="bold")
    ax0.set_xlabel("Crossline (índice)"); ax0.set_ylabel("Amostra de Tempo (TWT)")

    # 2. Inline Rótulos de Fácies
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.imshow(np.asarray(lab[mid_i]).T - 1, cmap=FACIES_CMAP, vmin=0, vmax=5, aspect="auto", interpolation="nearest")
    ax1.set_title(f" Rótulos Estratigráficos — Inline {mid_i + 100}", fontweight="bold")
    ax1.set_xlabel("Crossline (índice)"); ax1.set_ylabel("Amostra de Tempo (TWT)")

    # 3. Crossline Sísmica + Fácies sobrepostas
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.imshow(np.asarray(vol[:, mid_x, :]).T, cmap="gray", vmin=vmin, vmax=vmax, aspect="auto")
    ax2.imshow(np.asarray(lab[:, mid_x, :]).T - 1, cmap=FACIES_CMAP, vmin=0, vmax=5, alpha=0.42, aspect="auto", interpolation="nearest")
    ax2.set_title(f"Crossline {mid_x + 300} (Sísmica + Fácies)", fontweight="bold")
    ax2.set_xlabel("Inline (índice)"); ax2.set_ylabel("Amostra de Tempo (TWT)")

    # 4. Time-slice horizontal
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.imshow(np.asarray(vol[:, :, mid_t]), cmap="gray", vmin=vmin, vmax=vmax, aspect="auto")
    ax3.imshow(np.asarray(lab[:, :, mid_t]) - 1, cmap=FACIES_CMAP, vmin=0, vmax=5, alpha=0.45, aspect="auto", interpolation="nearest")
    ax3.set_title(f"Time-Slice t={252 + mid_t*4} ms (Mapa em Planta)", fontweight="bold")
    ax3.set_xlabel("Crossline (índice)"); ax3.set_ylabel("Inline (índice)")

    # 5. Esquema dos 5 Folds Espaciais (sem vazamento)
    ax4 = fig.add_subplot(gs[1, 1])
    bounds = fold_bounds(nx, 5)
    fold_colors = ["#e74c3c", "#3498db", "#2ecc71", "#9b59b6", "#f39c12"]
    ax4.imshow(np.asarray(vol[:, :, mid_t]), cmap="gray", vmin=vmin, vmax=vmax, aspect="auto")
    for f_idx, (lo, hi) in enumerate(bounds):
        ax4.axvspan(lo, hi, color=fold_colors[f_idx], alpha=0.35, label=f"Fold {f_idx} [{lo}:{hi}]")
        ax4.axvline(lo, color="white", ls="--", lw=1.0)
    ax4.set_title("Protocolo 5-Fold Espacial em Faixas (Crosslines)", fontweight="bold")
    ax4.set_xlabel("Crossline (índice)"); ax4.set_ylabel("Inline (índice)")
    ax4.legend(loc="lower right", fontsize=7.5, framealpha=0.9)

    # 6. Distribuição percentual de voxels por fácies
    ax5 = fig.add_subplot(gs[1, 2])
    ids, counts = np.unique(np.asarray(lab[::2, ::2, ::2]), return_counts=True)
    pcts = 100.0 * counts / counts.sum()
    short_labels = [f"F{i}" for i in ids]
    bars = ax5.bar(short_labels, pcts, color=FACIES_COLORS, edgecolor="black", linewidth=0.8)
    for bar, p in zip(bars, pcts):
        ax5.text(bar.get_x() + bar.get_width() / 2, p + 0.6, f"{p:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax5.set_ylim(0, max(pcts) * 1.22)
    ax5.set_ylabel("Proporção do Volume (%)")
    ax5.set_title("Distribuição Volumétrica das 6 Fácies", fontweight="bold")
    ax5.grid(axis="y", alpha=0.3)

    patches = [mpatches.Patch(color=FACIES_COLORS[i], label=FACIES_NAMES_F3[i]) for i in range(6)]
    fig.legend(handles=patches, loc="lower center", ncol=3, fontsize=8.5, bbox_to_anchor=(0.5, -0.02), frameon=True)

    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_qualitative_comparison(
    run_dirs: Dict[str, str | Path],
    fold: int,
    out_png: str | Path,
) -> None:
    """
    Compara lado a lado Sísmica, Ground Truth e as predições de cada modelo (ex.: 2D U-Net vs
    3D U-Net vs 3D UNETR) tanto em Inline quanto em Crossline (onde ficam visíveis as
    descontinuidades inter-fatias do 2D).
    """
    loaded = {}
    for label, rdir in run_dirs.items():
        npz_path = Path(rdir) / f"fold_{fold}" / "val_sample_slices.npz"
        if npz_path.exists():
            loaded[label] = dict(np.load(npz_path))

    if not loaded:
        return

    first = next(iter(loaded.values()))
    n_cols = 2 + len(loaded)
    fig, axes = plt.subplots(2, n_cols, figsize=(3.6 * n_cols, 7.5), constrained_layout=True)

    vmin, vmax = np.percentile(first["inline_seis"], [2, 98])

    # Linha 0: Seção Inline (dentro da faixa de validação)
    axes[0, 0].imshow(first["inline_seis"].T, cmap="gray", vmin=vmin, vmax=vmax, aspect="auto")
    axes[0, 0].set_title("Sísmica (Inline Central)", fontweight="bold")
    axes[0, 1].imshow(first["inline_gt"].T, cmap=FACIES_CMAP, vmin=0, vmax=5, aspect="auto", interpolation="nearest")
    axes[0, 1].set_title("Ground Truth (Inline)", fontweight="bold")

    # Linha 1: Seção Crossline (perpendicular às inlines -> revela continuidade espacial 3D!)
    axes[1, 0].imshow(first["xline_seis"].T, cmap="gray", vmin=vmin, vmax=vmax, aspect="auto")
    axes[1, 0].set_title("Sísmica (Crossline Central)", fontweight="bold")
    axes[1, 1].imshow(first["xline_gt"].T, cmap=FACIES_CMAP, vmin=0, vmax=5, aspect="auto", interpolation="nearest")
    axes[1, 1].set_title("Ground Truth (Crossline)", fontweight="bold")

    for col_idx, (model_label, data) in enumerate(loaded.items(), start=2):
        axes[0, col_idx].imshow(data["inline_pred"].T, cmap=FACIES_CMAP, vmin=0, vmax=5, aspect="auto", interpolation="nearest")
        axes[0, col_idx].set_title(f"{model_label} (Inline)", fontweight="bold")

        axes[1, col_idx].imshow(data["xline_pred"].T, cmap=FACIES_CMAP, vmin=0, vmax=5, aspect="auto", interpolation="nearest")
        axes[1, col_idx].set_title(f"{model_label} (Crossline)", fontweight="bold")

    for r in range(2):
        for c in range(n_cols):
            axes[r, c].set_xlabel("Crossline" if r == 0 else "Inline")
            if c == 0:
                axes[r, c].set_ylabel("Tempo (amostras)")

    patches = [mpatches.Patch(color=FACIES_COLORS[i], label=f"Fácies {i+1}") for i in range(6)]
    fig.legend(handles=patches, loc="lower center", ncol=6, fontsize=9, bbox_to_anchor=(0.5, -0.05))

    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_quantitative_summary(
    summaries: Dict[str, dict],
    out_png: str | Path,
) -> None:
    """Plota curvas de convergência de perda, Dice por classe dos modelos locais e benchmark Pham et al."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), constrained_layout=True)

    # Painel 1: Curvas de Loss de Treino (Fold 0)
    ax0 = axes[0]
    for name, summ in summaries.items():
        hist = summ["folds"][0]["history"]
        epochs = [h["epoch"] for h in hist]
        losses = [h["train_loss"] for h in hist]
        ax0.plot(epochs, losses, marker="o", markersize=4, lw=2.0, label=f"{name} ({summ['parameters_millions']:.2f}M)")
    ax0.set_title("Convergência da Perda de Treino", fontweight="bold")
    ax0.set_xlabel("Época"); ax0.set_ylabel("Loss"); ax0.grid(alpha=0.3); ax0.legend(fontsize=8.5)

    # Painel 2: Dice (%) por Classe nos Dados Reais Extraídos
    ax1 = axes[1]
    x = np.arange(6)
    width = 0.8 / max(1, len(summaries))
    for idx, (name, summ) in enumerate(summaries.items()):
        vals = summ["dice_per_class_mean_pct"]
        offset = (idx - (len(summaries) - 1) / 2) * width
        ax1.bar(x + offset, vals, width=width, label=f"{name} (Média: {summ['dice_overall_mean_pct']:.1f}%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"F{i+1}" for i in range(6)])
    ax1.set_ylim(0, 105)
    ax1.set_ylabel("Dice Score (%)")
    ax1.set_title("Dice por intervalo (execução exploratória)", fontweight="bold")
    ax1.grid(axis="y", alpha=0.3); ax1.legend(fontsize=8.5)

    # Painel 3: Referência Literatura Pham et al. (2026) - Eficiência vs Acurácia
    ax2 = axes[2]
    lit_names = list(PHAM_BENCHMARK_F3.keys())
    lit_dice = [PHAM_BENCHMARK_F3[k]["dice_avg"] for k in lit_names]
    lit_params = [PHAM_BENCHMARK_F3[k]["params_m"] for k in lit_names]
    colors_lit = ["#27ae60", "#2980b9", "#e67e22"]
    bars = ax2.bar(["3D U-Net\n(2.51M)", "SegMamba\n(67.4M)", "UNETR\n(146.6M)"], lit_dice, color=colors_lit, edgecolor="black")
    for b, d in zip(bars, lit_dice):
        ax2.text(b.get_x() + b.get_width() / 2, d + 0.8, f"{d:.2f}%", ha="center", fontweight="bold")
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("Dice reportado (%)")
    ax2.set_title("Literatura (protocolo distinto; não comparar diretamente)", fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)

    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=180, bbox_inches="tight")
    plt.close(fig)
