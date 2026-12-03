"""Motor de treinamento e validação 5-fold espacial para 3D U-Net, 2D U-Net e 3D UNETR."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .config import ExperimentConfig, resolve_device, set_global_seed
from .dataset import Cube3DDataset, Slice2DDataset, compute_train_stats, regions_for_fold
from .losses import build_loss
from .metrics import evaluate_2d_volume, evaluate_3d_volume
from .models import build_model, count_parameters


def build_optimizer(cfg: ExperimentConfig, params):
    opt = cfg.optim.lower()
    if opt == "adam":
        return torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    if opt == "adamw":
        return torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    if opt == "sgd":
        return torch.optim.SGD(params, lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay)
    raise ValueError(f"Otimizador inválido: {cfg.optim}")


def verify_labels_sample(lab: np.ndarray, n_classes: int, offset: int) -> None:
    sample_u = np.unique(np.asarray(lab[::8, ::8, ::8]))
    shifted = sample_u.astype(np.int64) - offset
    if shifted.min() < 0 or shifted.max() >= n_classes:
        raise ValueError(
            f"Rótulos {sample_u.tolist()} com label_offset={offset} caem fora de [0, {n_classes})."
        )


def train_single_fold(cfg: ExperimentConfig, fold: int, save_slices: bool = True) -> Dict[str, object]:
    """Treina e avalia um único fold seguindo estritamente o protocolo sem data leakage."""
    set_global_seed(cfg.seed + fold)
    device = resolve_device(cfg.device)

    vol = np.load(cfg.volume_path, mmap_mode="r")
    lab = np.load(cfg.labels_path, mmap_mode="r")
    if vol.ndim != 3 or vol.shape != lab.shape:
        raise ValueError(f"Shapes incompatíveis: volume={vol.shape}, labels={lab.shape}")
    verify_labels_sample(lab, cfg.num_classes, cfg.label_offset)

    train_regs, val_reg = regions_for_fold(vol.shape, cfg.split_axis, fold, cfg.folds)
    full_val_reg = val_reg
    if cfg.eval_extent is not None or cfg.eval_shape is not None:
        requested_shape = cfg.eval_shape or [cfg.eval_extent] * 3
        if len(requested_shape) != 3 or any(int(x) < 1 for x in requested_shape):
            raise ValueError("eval_shape precisa conter três inteiros positivos.")
        cropped = []
        for (lo, hi), requested in zip(val_reg, requested_shape):
            length = min(int(requested), hi - lo)
            start = lo + (hi - lo - length) // 2
            cropped.append((start, start + length))
        val_reg = tuple(cropped)
    mean, std = compute_train_stats(vol, train_regs)

    is_2d = cfg.model.lower() == "unet2d"
    if is_2d:
        train_ds = Slice2DDataset(
            vol_path=cfg.volume_path,
            lab_path=cfg.labels_path,
            regions=train_regs,
            patch_size=cfg.cube,
            stride=cfg.stride,
            inline_step=4,
            mean=mean,
            std=std,
            label_offset=cfg.label_offset,
            augment=cfg.augment,
        )
    else:
        train_ds = Cube3DDataset(
            vol_path=cfg.volume_path,
            lab_path=cfg.labels_path,
            regions=train_regs,
            cube=cfg.cube,
            stride=cfg.stride,
            mean=mean,
            std=std,
            label_offset=cfg.label_offset,
            augment=cfg.augment,
        )
        val_ds_3d = Cube3DDataset(
            vol_path=cfg.volume_path,
            lab_path=cfg.labels_path,
            regions=[val_reg],
            cube=cfg.cube,
            stride=cfg.stride,
            mean=mean,
            std=std,
            label_offset=cfg.label_offset,
            augment=False,
        )

    total_train_items = len(train_ds)
    if cfg.limit_train_items is not None and cfg.limit_train_items < len(train_ds):
        # Amostra uniformemente ao longo de todo o bloco de treino para cobrir todas as profundidades/regiões
        indices = np.linspace(0, len(train_ds) - 1, cfg.limit_train_items).round().astype(int).tolist()
        train_ds = Subset(train_ds, indices)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        drop_last=False,
    )

    model = build_model(
        cfg.model,
        n_classes=cfg.num_classes,
        base_channels=cfg.base_channels,
        cube_size=cfg.cube,
    ).to(device)
    n_params = count_parameters(model)

    criterion = build_loss(cfg.loss, n_classes=cfg.num_classes)
    optimizer = build_optimizer(cfg, model.parameters())
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, cfg.epochs))
        if cfg.sched == "cosine"
        else None
    )

    use_amp = bool(cfg.amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    out_dir = Path(cfg.out_dir) / f"fold_{fold}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"\n[Treino] Modelo={cfg.model.upper()} ({n_params/1e6:.2f}M params) | "
        f"Fold={fold}/{cfg.folds - 1} | Device={device} | "
        f"Itens Treino={len(train_ds)}/{total_train_items} | Cube/Patch={cfg.cube}"
    )

    history: List[Dict[str, float]] = []
    # monotonic evita saltos caso o relógio do sistema seja ajustado durante o treino.
    t_fold_start = time.monotonic()

    for epoch in range(1, cfg.epochs + 1):
        t_ep = time.monotonic()
        model.train()
        running_loss = 0.0
        n_batches = 0

        for x, y, _ in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)

            if use_amp:
                with torch.autocast(device_type="cuda", enabled=True):
                    logits = model(x)
                    loss = criterion(logits, y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(x)
                loss = criterion(logits, y)
                loss.backward()
                optimizer.step()

            running_loss += float(loss.item())
            n_batches += 1

        if scheduler is not None:
            scheduler.step()

        avg_loss = running_loss / max(1, n_batches)
        cur_lr = float(optimizer.param_groups[0]["lr"])
        ep_sec = time.monotonic() - t_ep

        rec: Dict[str, float] = {
            "epoch": epoch,
            "train_loss": round(avg_loss, 6),
            "lr": cur_lr,
            "time_sec": round(ep_sec, 2),
        }

        if cfg.eval_every > 0 and epoch % cfg.eval_every == 0 and epoch < cfg.epochs:
            if is_2d:
                ev, _ = evaluate_2d_volume(
                    model, val_reg, cfg.volume_path, cfg.labels_path, mean, std,
                    cfg.label_offset, cfg.cube, cfg.stride, device, cfg.num_classes,
                    batch_size=max(4, cfg.eval_batch_size * 4), return_sample_slices=False,
                )
            else:
                ev, _ = evaluate_3d_volume(
                    model, val_ds_3d, device, cfg.num_classes,
                    batch_size=cfg.eval_batch_size, num_workers=cfg.num_workers,
                    return_sample_slices=False,
                )
            rec["val_dice_mean"] = float(ev["dice_mean"])
            print(
                f"  Época {epoch:03d}/{cfg.epochs:03d} | loss={avg_loss:.4f} | "
                f"val_dice={ev['dice_mean']*100:.2f}% | lr={cur_lr:.2e} | {ep_sec:.1f}s"
            )
        else:
            print(
                f"  Época {epoch:03d}/{cfg.epochs:03d} | loss={avg_loss:.4f} | "
                f"lr={cur_lr:.2e} | {ep_sec:.1f}s"
            )

        history.append(rec)

    # Avaliação final na última época (protocolo estrito de Pham et al., 2026: sem selecionar checkpoint na validação)
    is_cropped_eval = cfg.eval_extent is not None or cfg.eval_shape is not None
    eval_scope = "recorte central da validação" if is_cropped_eval else "faixa completa de validação"
    print(f"[Avaliação] Recompondo {eval_scope} (Fold {fold})...")
    if is_2d:
        final_metrics, slices_dict = evaluate_2d_volume(
            model, val_reg, cfg.volume_path, cfg.labels_path, mean, std,
            cfg.label_offset, cfg.cube, cfg.stride, device, cfg.num_classes,
            batch_size=max(4, cfg.eval_batch_size * 4), return_sample_slices=save_slices,
        )
    else:
        final_metrics, slices_dict = evaluate_3d_volume(
            model, val_ds_3d, device, cfg.num_classes,
            batch_size=cfg.eval_batch_size, num_workers=cfg.num_workers,
            return_sample_slices=save_slices,
        )

    total_sec = round(time.monotonic() - t_fold_start, 2)
    print(
        f"[Resultado Fold {fold}] Dice Médio = {final_metrics['dice_mean']*100:.2f}% | "
        f"Acurácia Voxel = {final_metrics['voxel_accuracy']*100:.2f}% | "
        f"Descontinuidade Inline = {final_metrics['inline_discontinuity']*100:.2f}% | "
        f"Tempo Total = {total_sec:.1f}s"
    )

    # Salvar modelo da última época e fatias de inspeção qualitativa
    torch.save(
        {
            "model_name": cfg.model,
            "state_dict": model.state_dict(),
            "fold": fold,
            "mean": mean,
            "std": std,
            "config": cfg.to_dict(),
        },
        out_dir / "last_model.pt",
    )
    if slices_dict is not None:
        np.savez_compressed(out_dir / "val_sample_slices.npz", **slices_dict)

    fold_summary = {
        "fold": fold,
        "model": cfg.model,
        "parameters": n_params,
        "parameters_millions": round(n_params / 1e6, 4),
        "device": str(device),
        "train_mean": round(mean, 4),
        "train_std": round(std, 4),
        "val_region": [list(r) for r in val_reg],
        "full_val_region": [list(r) for r in full_val_reg],
        "evaluation_voxels": int(np.prod([hi - lo for lo, hi in val_reg])),
        "evaluation_is_cropped": is_cropped_eval,
        "total_time_sec": total_sec,
        "history": history,
        **final_metrics,
    }
    (out_dir / "fold_metrics.json").write_text(
        json.dumps(fold_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return fold_summary


def run_experiment(cfg: ExperimentConfig) -> Dict[str, object]:
    """Executa todos os folds solicitados em `cfg.run_folds` e agrega estatísticas média ± desvio."""
    out_root = Path(cfg.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    cfg.save_json(out_root / "config.json")

    folds_to_run = cfg.run_folds if cfg.run_folds is not None else list(range(cfg.folds))
    fold_results = []
    for f in folds_to_run:
        res = train_single_fold(cfg, fold=f, save_slices=True)
        fold_results.append(res)

    dice_matrix = np.array([r["dice_per_class"] for r in fold_results], dtype=np.float64) * 100.0
    ddof = 1 if len(dice_matrix) > 1 else 0
    dice_mean_cls = np.array([
        np.mean(col[np.isfinite(col)]) if np.isfinite(col).any() else np.nan
        for col in dice_matrix.T
    ])
    dice_std_cls = np.array([
        np.std(col[np.isfinite(col)], ddof=ddof) if np.isfinite(col).sum() > ddof else 0.0
        for col in dice_matrix.T
    ])
    fold_means = np.array([
        np.mean(row[np.isfinite(row)]) if np.isfinite(row).any() else np.nan
        for row in dice_matrix
    ])

    summary = {
        "model": cfg.model,
        "parameters": fold_results[0]["parameters"],
        "parameters_millions": fold_results[0]["parameters_millions"],
        "folds_executed": folds_to_run,
        "dice_per_class_mean_pct": [round(float(x), 2) for x in dice_mean_cls],
        "dice_per_class_std_pct": [round(float(x), 2) for x in dice_std_cls],
        "dice_overall_mean_pct": round(float(fold_means.mean()), 2),
        "dice_overall_std_pct": round(float(fold_means.std(ddof=ddof)), 2),
        "voxel_accuracy_mean_pct": round(
            float(np.mean([r["voxel_accuracy"] for r in fold_results]) * 100.0), 2
        ),
        "inline_discontinuity_mean_pct": round(
            float(np.mean([r["inline_discontinuity"] for r in fold_results]) * 100.0), 3
        ),
        "folds": fold_results,
    }
    (out_root / "summary_results.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary
