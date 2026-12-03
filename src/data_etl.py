"""Pipeline ETL geofísico: extrai volume sísmico 3D (SEG-Y) e horizontes reais do F3_Demo_2023.zip."""

from __future__ import annotations

import json
import struct
import time
import zipfile
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from scipy.ndimage import distance_transform_edt

from .config import FACIES_NAMES_F3

# Geometria afim oficial do levantamento F3 (extraída de F3_Demo_2023/.survey)
# X = X0 + A11 * inline + A12 * crossline
# Y = Y0 + A21 * inline + A22 * crossline
SURVEY_X0 = 598408.2476
SURVEY_A11 = -0.6980137931
SURVEY_A12 = 24.99024752
SURVEY_Y0 = 6070847.887
SURVEY_A21 = 24.98965517
SURVEY_A22 = 0.6984323432

# Recorte padrão do benchmark F3: 601 inlines × 901 crosslines × 255 amostras verticais
INLINE_MIN, INLINE_MAX = 100, 700      # 601 inlines
XLINE_MIN, XLINE_MAX = 300, 1200       # 901 crosslines
T_START_IDX = 62                       # Índice inicial (t = 4 + 62*4 = 252 ms)
N_TIME_SAMPLES = 255                   # Janela de 255 amostras (252 ms a 1268 ms, dt = 4 ms)

# Os 5 horizontes regionais contínuos (>98.5% cobertura no bloco F3) em ordem estratigráfica (topo -> base)
HORIZON_FILES_TOP_TO_BASE = [
    ("Shallow", "F3_Demo_2023/Rawdata/Surface_data/F3-Horizon-Shallow.txt"),
    ("FS8", "F3_Demo_2023/Rawdata/Surface_data/F3-Horizon-FS8.txt"),
    ("FS7", "F3_Demo_2023/Rawdata/Surface_data/F3-Horizon-FS7.txt"),
    ("Truncation", "F3_Demo_2023/Rawdata/Surface_data/F3-Horizon-Truncation.txt"),
    ("MFS4", "F3_Demo_2023/Rawdata/Surface_data/F3-Horizon-MFS4.txt"),
]


def utm_to_inline_xline(xy: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Converte coordenadas UTM ED50 Zona 31N (X, Y) em índices inteiros (inline, crossline)."""
    a_mat = np.array([[SURVEY_A11, SURVEY_A12], [SURVEY_A21, SURVEY_A22]], dtype=np.float64)
    a_inv = np.linalg.inv(a_mat)
    shifted = xy.astype(np.float64) - np.array([SURVEY_X0, SURVEY_Y0], dtype=np.float64)
    bins = shifted @ a_inv.T
    inl = np.rint(bins[:, 0]).astype(np.int32)
    xln = np.rint(bins[:, 1]).astype(np.int32)
    return inl, xln


def extract_horizons_from_zip(
    zip_path: str | Path,
    n_inl: int = 601,
    n_xln: int = 901,
) -> Tuple[np.ndarray, Dict[str, dict]]:
    """
    Lê os 5 horizontes estratigráficos regionais em ms, interpola bordas faltantes (~1%)
    e aplica a lei da superposição estratigráfica (não-cruzamento de camadas).
    """
    surfaces = []
    stats = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        for h_name, member in HORIZON_FILES_TOP_TO_BASE:
            raw_txt = zf.read(member).decode("latin1")
            arr = np.fromstring(raw_txt, sep="\t").reshape(-1, 3)
            inl, xln = utm_to_inline_xline(arr[:, :2])

            i_idx = inl - INLINE_MIN
            x_idx = xln - XLINE_MIN
            valid = (
                (i_idx >= 0) & (i_idx < n_inl)
                & (x_idx >= 0) & (x_idx < n_xln)
                & (arr[:, 2] < 9999.0)
            )

            grid = np.full((n_inl, n_xln), np.nan, dtype=np.float32)
            grid[i_idx[valid], x_idx[valid]] = arr[valid, 2].astype(np.float32)
            cov_pct = float(100.0 * (~np.isnan(grid)).sum() / grid.size)

            # Preenche ~1% de pixels nas bordas por vizinho mais próximo euclidiano
            nan_mask = np.isnan(grid)
            if nan_mask.any():
                nearest_idx = distance_transform_edt(
                    nan_mask, return_distances=False, return_indices=True
                )
                grid = grid[tuple(nearest_idx)]

            surfaces.append(grid)
            stats[h_name] = {
                "coverage_pct": round(cov_pct, 2),
                "twt_min_ms": round(float(grid.min()), 2),
                "twt_median_ms": round(float(np.median(grid)), 2),
                "twt_max_ms": round(float(grid.max()), 2),
            }

    stacked = np.stack(surfaces, axis=0)  # (5, 601, 901)
    # Garante truncamento geológico consistente (horizonte inferior >= horizonte superior)
    stacked = np.maximum.accumulate(stacked, axis=0)
    return stacked, stats


def extract_seismic_cube_from_zip(
    zip_path: str | Path,
    segy_member: str = "F3_Demo_2023/Rawdata/Seismic_data.sgy",
    chunk_traces: int = 25000,
) -> Tuple[np.ndarray, dict]:
    """
    Lê diretamente o cubo SEG-Y 3D (formato IBM/IEEE/Int16 rev1) em streaming de dentro do .zip,
    sem precisar descompactar os 4,78 GB em disco.
    """
    n_inl = INLINE_MAX - INLINE_MIN + 1
    n_xln = XLINE_MAX - XLINE_MIN + 1
    cube = np.zeros((n_inl, n_xln, N_TIME_SAMPLES), dtype=np.float32)
    populated = np.zeros((n_inl, n_xln), dtype=bool)

    with zipfile.ZipFile(zip_path, "r") as zf:
        info = zf.getinfo(segy_member)
        total_bytes = info.file_size

        with zf.open(segy_member, "r") as f:
            _ = f.read(3200)  # Textual header (EBCDIC)
            bhead = f.read(400)
            dt_us, _, ns, _, fmt = struct.unpack(">HHHHH", bhead[16:26])
            if fmt != 3:
                raise ValueError(f"Formato SEG-Y inesperado: fmt={fmt} (esperado 3 = Int16 2 bytes).")

            bytes_per_sample = 2
            trace_bytes = 240 + ns * bytes_per_sample
            n_traces = (total_bytes - 3600) // trace_bytes

            # Tipo estruturado NumPy para vetorizar a leitura de dezenas de milhares de traços por vez
            trace_dtype = np.dtype([
                ("pad1", "V108"),
                ("delrt", ">i2"),
                ("pad2", "V78"),
                ("inl", ">i4"),
                ("xln", ">i4"),
                ("pad3", "V44"),
                ("samples", f">{ns}i2"),
            ])
            assert trace_dtype.itemsize == trace_bytes

            read_traces = 0
            delrt_ms = 4
            while read_traces < n_traces:
                n_batch = min(chunk_traces, n_traces - read_traces)
                raw = f.read(n_batch * trace_bytes)
                if not raw:
                    break
                actual = len(raw) // trace_bytes
                batch = np.frombuffer(raw[: actual * trace_bytes], dtype=trace_dtype)
                if read_traces == 0 and len(batch) > 0:
                    delrt_ms = int(batch["delrt"][0])

                i_idx = batch["inl"] - INLINE_MIN
                x_idx = batch["xln"] - XLINE_MIN
                mask = (i_idx >= 0) & (i_idx < n_inl) & (x_idx >= 0) & (x_idx < n_xln)

                if mask.any():
                    ii = i_idx[mask]
                    xx = x_idx[mask]
                    samp = batch["samples"][mask, T_START_IDX : T_START_IDX + N_TIME_SAMPLES]
                    cube[ii, xx, :] = samp.astype(np.float32)
                    populated[ii, xx] = True

                read_traces += actual

    # Caso algum traço de borda esteja ausente no levantamento, preenche pelo traço vizinho mais próximo
    missing_traces = ~populated
    if missing_traces.any():
        nearest = distance_transform_edt(missing_traces, return_distances=False, return_indices=True)
        cube = cube[nearest[0], nearest[1], :]

    segy_meta = {
        "dt_ms": dt_us / 1000.0,
        "ns_raw": ns,
        "delrt_ms": delrt_ms,
        "n_traces_total": n_traces,
        "populated_grid_pct": round(float(100.0 * populated.sum() / populated.size), 2),
        "twt_window_ms": [
            float(delrt_ms + T_START_IDX * (dt_us / 1000.0)),
            float(delrt_ms + (T_START_IDX + N_TIME_SAMPLES - 1) * (dt_us / 1000.0)),
        ],
    }
    return cube, segy_meta


def build_f3_dataset(
    zip_path: str | Path,
    out_seismic_path: str | Path,
    out_labels_path: str | Path,
    out_meta_path: str | Path,
    force: bool = False,
) -> dict:
    """
    Executa o pipeline ETL completo:
      F3_Demo_2023.zip -> f3_seismic.npy (float32), f3_labels.npy (uint8, 1..6), f3_metadata.json
    """
    out_vol = Path(out_seismic_path)
    out_lab = Path(out_labels_path)
    out_meta = Path(out_meta_path)

    if out_vol.exists() and out_lab.exists() and out_meta.exists() and not force:
        print(f"[ETL] Arquivos processados já encontrados em {out_vol.parent}. Pulando extração.")
        return json.loads(out_meta.read_text(encoding="utf-8"))

    t0 = time.time()
    out_vol.parent.mkdir(parents=True, exist_ok=True)
    out_lab.parent.mkdir(parents=True, exist_ok=True)
    out_meta.parent.mkdir(parents=True, exist_ok=True)

    print(f"[ETL 1/3] Extraindo e interpolando os 5 horizontes estratigráficos de {zip_path}...")
    surfaces_ms, horizon_stats = extract_horizons_from_zip(zip_path)

    print("[ETL 2/3] Lendo cubo sísmico 3D real (Seismic_data.sgy) em streaming...")
    seismic_cube, segy_meta = extract_seismic_cube_from_zip(zip_path)

    print("[ETL 3/3] Construindo cubo volumétrico de 6 fácies estratigráficas (601×901×255)...")
    dt_ms = segy_meta["dt_ms"]
    delrt_ms = segy_meta["delrt_ms"]
    t_axis_ms = delrt_ms + np.arange(T_START_IDX, T_START_IDX + N_TIME_SAMPLES, dtype=np.float32) * dt_ms

    # Rótulo voxel a voxel (1..6): 1 + número de horizontes mais rasos que t
    labels_cube = (1 + (t_axis_ms[None, None, :] >= surfaces_ms[:, :, :, None]).sum(axis=0)).astype(np.uint8)

    np.save(out_vol, seismic_cube)
    np.save(out_lab, labels_cube)

    # Salva também os horizontes em unidades de amostra vertical (0..254) para visualização estratigráfica
    horizons_sample_idx = (surfaces_ms - t_axis_ms[0]) / dt_ms
    horizons_out = out_vol.parent / "f3_horizons_idx.npy"
    np.save(horizons_out, horizons_sample_idx.astype(np.float32))

    ids, counts = np.unique(labels_cube, return_counts=True)
    class_dist = {
        int(k): {
            "name": FACIES_NAMES_F3[int(k) - 1],
            "voxels": int(c),
            "percentage": round(float(100.0 * c / labels_cube.size), 2),
        }
        for k, c in zip(ids, counts)
    }

    metadata = {
        "dataset": "Netherlands North Sea F3 Block (Real 3D Seismic + Horizons)",
        # Keep metadata portable when the project folder is moved or shared.
        "source_archive": Path(zip_path).name,
        "shape": list(seismic_cube.shape),
        "inline_range": [INLINE_MIN, INLINE_MAX],
        "crossline_range": [XLINE_MIN, XLINE_MAX],
        "segy_info": segy_meta,
        "amplitude_stats": {
            "min": float(seismic_cube.min()),
            "max": float(seismic_cube.max()),
            "mean": float(seismic_cube.mean()),
            "std": float(seismic_cube.std()),
        },
        "horizons": horizon_stats,
        "classes": class_dist,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    out_meta.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[ETL] Concluído em {metadata['elapsed_seconds']}s -> {out_vol} & {out_lab}")
    return metadata
