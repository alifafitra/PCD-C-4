"""
transform_statistics.py - Statistik transformasi DWT dan DCT (Package 02).

Tanggung jawab modul:
    * Statistik sub-band DWT (LL, LH, HL, HH): min, max, mean, median, std, variance, energi.
    * Statistik koefisien DCT: statistik seluruh koefisien dan koefisien embedding.
    * Statistik hybrid: ringkasan pipeline DWT-DCT, waktu transformasi, metrik rekonstruksi.
    * Ekspor statistik ke CSV di outputs/metrics/.

Semua statistik dihitung dari data aktual (bukan nilai placeholder).

Dependencies:
    numpy, pandas, time (perf_counter)

Kompatibilitas:
    * Menerima output dari dwt_haar.py dan hybrid_dwt_dct.py.
    * Format CSV konsisten dan dapat dibaca oleh anggota tim lain.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

import config  # untuk OUTPUT_METRICS_DIR

logger = logging.getLogger(__name__)

PathLike = Union[str, Path]


# ===========================================================================
# A. Statistik Dasar Array
# ===========================================================================

def calculate_array_statistics(
    array: np.ndarray,
    name: str = "",
) -> Dict[str, Any]:
    """
    Menghitung statistik dasar satu array numerik (kanal, sub-band, atau koefisien).

    Statistik yang dihitung:
        * name       : label array.
        * shape      : dimensi array.
        * dtype      : tipe data.
        * n_elements : jumlah elemen.
        * min        : nilai minimum.
        * max        : nilai maksimum.
        * mean       : rata-rata.
        * median     : nilai tengah.
        * std        : standar deviasi populasi (ddof=0).
        * variance   : variansi populasi (ddof=0).

    Args:
        array: ndarray numerik, minimal 1D.
        name : label (opsional).

    Returns:
        dict berisi statistik di atas.

    Raises:
        TypeError : array bukan ndarray.
        ValueError: array kosong.
    """
    if not isinstance(array, np.ndarray):
        raise TypeError(f"Input harus np.ndarray, diterima {type(array).__name__}.")
    if array.size == 0:
        raise ValueError("Array tidak boleh kosong.")

    a = array.astype(np.float64).ravel()
    return {
        "name": name,
        "shape": tuple(array.shape),
        "dtype": str(array.dtype),
        "n_elements": int(array.size),
        "min": float(np.min(a)),
        "max": float(np.max(a)),
        "mean": float(np.mean(a)),
        "median": float(np.median(a)),
        "std": float(np.std(a, ddof=0)),
        "variance": float(np.var(a, ddof=0)),
    }


# ===========================================================================
# B. Statistik DWT Sub-band
# ===========================================================================

def calculate_dwt_statistics(
    coefficients: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
) -> Dict[str, Dict[str, Any]]:
    """
    Menghitung statistik untuk setiap sub-band DWT (LL, LH, HL, HH).

    Statistik per sub-band:
        * Semua statistik dari calculate_array_statistics.
        * energy       : Σ x_i² (energi L2 squared).
        * percent_energy: persentase energi sub-band terhadap total.

    Args:
        coefficients: tuple (LL, LH, HL, HH), masing-masing ndarray 2D float64.

    Returns:
        dict berisi kunci 'LL', 'LH', 'HL', 'HH', 'summary':
            stats['LL'] = {statistik sub-band LL}
            stats['LH'] = {statistik sub-band LH}
            stats['HL'] = {statistik sub-band HL}
            stats['HH'] = {statistik sub-band HH}
            stats['summary'] = {energi total, persentase per sub-band}

    Raises:
        TypeError / ValueError: input tidak valid.
    """
    if not (isinstance(coefficients, (tuple, list)) and len(coefficients) == 4):
        raise TypeError("coefficients harus tuple/list 4 elemen (LL, LH, HL, HH).")

    ll, lh, hl, hh = coefficients
    names = ("LL", "LH", "HL", "HH")
    arrays = (ll, lh, hl, hh)

    # Hitung energi per sub-band
    energies: Dict[str, float] = {}
    for name, arr in zip(names, arrays):
        energies[name] = float(np.sum(arr.astype(np.float64) ** 2))

    total_energy = sum(energies.values())

    result: Dict[str, Any] = {}
    for name, arr in zip(names, arrays):
        s = calculate_array_statistics(arr, name=name)
        s["energy"] = energies[name]
        s["percent_energy"] = (
            100.0 * energies[name] / total_energy if total_energy > 0 else 0.0
        )
        result[name] = s

    result["summary"] = {
        "energy_total": total_energy,
        "percent_LL": result["LL"]["percent_energy"],
        "percent_LH": result["LH"]["percent_energy"],
        "percent_HL": result["HL"]["percent_energy"],
        "percent_HH": result["HH"]["percent_energy"],
        "subband_shapes": {n: tuple(a.shape) for n, a in zip(names, arrays)},
    }

    return result


# ===========================================================================
# C. Statistik DCT
# ===========================================================================

def calculate_dct_statistics(
    dct_blocks: List[List[np.ndarray]],
    selected_coefficients: Optional[np.ndarray] = None,
    block_size: int = 8,
    coeff_position: Tuple[int, int] = (2, 3),
) -> Dict[str, Any]:
    """
    Menghitung statistik koefisien DCT dari seluruh blok dan koefisien embedding.

    Args:
        dct_blocks           : List[List[ndarray]] (grid_H, grid_W) dari dct_transform.py.
        selected_coefficients: ndarray (32,32) koefisien embedding (opsional).
            Jika None, hanya statistik seluruh koefisien yang dihitung.
        block_size           : ukuran blok DCT.
        coeff_position       : posisi koefisien embedding (row, col).

    Returns:
        dict berisi:
            'all_coefficients'  : statistik seluruh koefisien DCT.
            'grid_shape'        : (grid_H, grid_W).
            'n_blocks'          : total blok.
            'block_size'        : ukuran blok.
            'total_coefficients': jumlah koefisien keseluruhan.
            'coeff_position'    : posisi koefisien terpilih.
            'embedding'         : statistik koefisien embedding (jika diberikan).
    """
    if not dct_blocks or not dct_blocks[0]:
        raise ValueError("dct_blocks kosong.")

    grid_h = len(dct_blocks)
    grid_w = len(dct_blocks[0])
    n_blocks = grid_h * grid_w

    # Kumpulkan seluruh koefisien menjadi array flat
    all_flat = np.array(
        [dct_blocks[gi][gj].ravel() for gi in range(grid_h) for gj in range(grid_w)],
        dtype=np.float64,
    ).ravel()

    all_stats = calculate_array_statistics(all_flat.reshape(-1), name="all_dct_coefficients")
    all_stats["energy"] = float(np.sum(all_flat ** 2))

    result: Dict[str, Any] = {
        "all_coefficients": all_stats,
        "grid_shape": (grid_h, grid_w),
        "n_blocks": n_blocks,
        "block_size": block_size,
        "total_coefficients": int(all_flat.size),
        "coeff_position": coeff_position,
    }

    # Statistik koefisien embedding
    if selected_coefficients is not None:
        emb_arr = np.asarray(selected_coefficients, dtype=np.float64)
        emb_stats = calculate_array_statistics(emb_arr.ravel().reshape(-1), name="embedding_coefficients")
        emb_stats["energy"] = float(np.sum(emb_arr ** 2))
        emb_stats["n_embedding_blocks"] = int(emb_arr.size)
        result["embedding"] = emb_stats
    else:
        result["embedding"] = None

    return result


# ===========================================================================
# D. Statistik Hybrid Pipeline
# ===========================================================================

def calculate_hybrid_statistics(
    channel: np.ndarray,
    channel_name: str,
    coefficients: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    dct_blocks: List[List[np.ndarray]],
    selected_coefficients: np.ndarray,
    n_embedding: int,
    block_size: int = 8,
    coeff_position: Tuple[int, int] = (2, 3),
    time_dwt: Optional[float] = None,
    time_dct: Optional[float] = None,
    reconstruction_metrics: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """
    Menghitung statistik pipeline hybrid DWT-DCT untuk satu kanal.

    Args:
        channel              : kanal input 2D (H, W).
        channel_name         : nama kanal ('R', 'G', 'B', 'Y', 'Cb', 'Cr').
        coefficients         : (LL, LH, HL, HH) sub-band DWT.
        dct_blocks           : koefisien DCT seluruh blok.
        selected_coefficients: koefisien embedding (n_embedding,) atau (wm_H, wm_W).
        n_embedding          : jumlah blok embedding (1.024).
        block_size           : ukuran blok DCT.
        coeff_position       : posisi koefisien.
        time_dwt             : waktu DWT dalam detik (opsional).
        time_dct             : waktu DCT dalam detik (opsional).
        reconstruction_metrics: {mse, psnr_db, max_abs_error} dari roundtrip test.

    Returns:
        dict berisi seluruh statistik pipeline hybrid.
    """
    ll, lh, hl, hh = coefficients
    grid_h = len(dct_blocks)
    grid_w = len(dct_blocks[0]) if grid_h > 0 else 0
    n_total_blocks = grid_h * grid_w
    n_unused_blocks = n_total_blocks - n_embedding

    # Statistik sub-band DWT
    dwt_stats = calculate_dwt_statistics(coefficients)

    # Statistik DCT
    sel_coeff_arr = np.asarray(selected_coefficients, dtype=np.float64).ravel()
    dct_stats = calculate_dct_statistics(
        dct_blocks,
        selected_coefficients=sel_coeff_arr.reshape(-1, 1).T.reshape(
            int(np.sqrt(n_embedding)), int(np.sqrt(n_embedding))
        ) if int(np.sqrt(n_embedding)) ** 2 == n_embedding else sel_coeff_arr.reshape(1, -1),
        block_size=block_size,
        coeff_position=coeff_position,
    )

    # Statistik kanal
    channel_stats = calculate_array_statistics(channel, name=channel_name)

    result: Dict[str, Any] = {
        "channel_name": channel_name,
        "channel_shape": tuple(channel.shape),
        "channel_dtype": str(channel.dtype),
        "channel_stats": channel_stats,
        "ll_shape": tuple(ll.shape),
        "n_total_blocks": n_total_blocks,
        "n_embedding_blocks": n_embedding,
        "n_unused_blocks": n_unused_blocks,
        "n_embedding_coefficients": n_embedding,
        "block_size": block_size,
        "coeff_position": coeff_position,
        "dwt_statistics": dwt_stats,
        "dct_statistics": dct_stats,
        "time_dwt_seconds": time_dwt,
        "time_dct_seconds": time_dct,
        "time_total_seconds": (
            (time_dwt or 0.0) + (time_dct or 0.0)
        ),
        "reconstruction_metrics": reconstruction_metrics or {},
    }

    return result


# ===========================================================================
# E. Print Statistik
# ===========================================================================

def print_statistics(stats: Dict[str, Any], title: str = "STATISTIK TRANSFORMASI") -> None:
    """
    Menampilkan statistik transformasi ke konsol dalam format yang mudah dibaca.

    Args:
        stats : dict dari calculate_hybrid_statistics atau calculate_dwt_statistics.
        title : judul tampilan.
    """
    sep = "=" * 70
    print(f"\n{sep}")
    print(f"  {title}")
    print(sep)

    # Kanal
    if "channel_name" in stats:
        print(f"  Kanal           : {stats['channel_name']}")
        print(f"  Dimensi kanal   : {stats['channel_shape']}")
        print(f"  Dtype kanal     : {stats['channel_dtype']}")
        if "channel_stats" in stats:
            cs = stats["channel_stats"]
            print(f"  Min / Max       : {cs['min']:.4f} / {cs['max']:.4f}")
            print(f"  Mean / Std      : {cs['mean']:.4f} / {cs['std']:.4f}")

    # Dimensi DWT
    if "ll_shape" in stats:
        print(f"\n  Sub-band LL     : {stats['ll_shape']}")
        print(f"  Total blok DCT  : {stats.get('n_total_blocks', 'N/A')}")
        print(f"  Blok embedding  : {stats.get('n_embedding_blocks', 'N/A')}")
        print(f"  Blok tidak pakai: {stats.get('n_unused_blocks', 'N/A')}")
        print(f"  Blok DCT size   : {stats.get('block_size', 'N/A')}×{stats.get('block_size', 'N/A')}")
        print(f"  Posisi koefisien: {stats.get('coeff_position', 'N/A')}")

    # Statistik DWT
    if "dwt_statistics" in stats and stats["dwt_statistics"]:
        ds = stats["dwt_statistics"]
        print(f"\n  {'Sub-band':<8} {'Dimensi':<14} {'Energi':>18} {'% Energi':>10}")
        print(f"  {'-'*8} {'-'*14} {'-'*18} {'-'*10}")
        for sb in ("LL", "LH", "HL", "HH"):
            if sb in ds:
                s = ds[sb]
                print(
                    f"  {sb:<8} {str(s['shape']):<14} {s['energy']:>18.4f} {s['percent_energy']:>9.4f}%"
                )
        if "summary" in ds:
            print(f"  {'TOTAL':<8} {'':14} {ds['summary']['energy_total']:>18.4f} {'100.0000%':>10}")

    # Statistik DCT
    if "dct_statistics" in stats and stats["dct_statistics"]:
        dcs = stats["dct_statistics"]
        ac = dcs.get("all_coefficients", {})
        print(f"\n  Koefisien DCT (semua):")
        print(f"    Min / Max    : {ac.get('min', 0):.4f} / {ac.get('max', 0):.4f}")
        print(f"    Mean / Std   : {ac.get('mean', 0):.4f} / {ac.get('std', 0):.4f}")
        print(f"    Total energi : {ac.get('energy', 0):.4f}")
        if dcs.get("embedding"):
            ec = dcs["embedding"]
            print(f"  Koefisien embedding (n={ec.get('n_elements','?')}):")
            print(f"    Min / Max    : {ec.get('min', 0):.4f} / {ec.get('max', 0):.4f}")
            print(f"    Mean / Std   : {ec.get('mean', 0):.4f} / {ec.get('std', 0):.4f}")

    # Waktu
    if "time_dwt_seconds" in stats and stats["time_dwt_seconds"] is not None:
        print(f"\n  Waktu DWT       : {stats['time_dwt_seconds']*1000:.3f} ms")
    if "time_dct_seconds" in stats and stats["time_dct_seconds"] is not None:
        print(f"  Waktu DCT       : {stats['time_dct_seconds']*1000:.3f} ms")
    if "time_total_seconds" in stats:
        print(f"  Waktu total     : {stats['time_total_seconds']*1000:.3f} ms")

    # Metrik rekonstruksi
    rm = stats.get("reconstruction_metrics", {})
    if rm:
        print(f"\n  MSE roundtrip   : {rm.get('mse', 'N/A'):.2e}")
        print(f"  PSNR roundtrip  : {rm.get('psnr_db', 'N/A'):.2f} dB")
        print(f"  Max abs error   : {rm.get('max_abs_error', 'N/A'):.2e}")

    print(sep)


# ===========================================================================
# F. Ekspor CSV
# ===========================================================================

def _flatten_stats_to_rows(stats: Dict[str, Any], prefix: str = "") -> List[Dict[str, Any]]:
    """
    Meratakan dict statistik menjadi baris-baris datar untuk CSV.
    Hanya nilai skalar (int, float, str, bool) yang diambil; dict/list diabaikan.
    """
    rows: List[Dict[str, Any]] = []
    flat: Dict[str, Any] = {}

    if prefix:
        flat["category"] = prefix

    # Bidang paling penting pada level teratas
    scalar_keys = [
        "channel_name", "channel_shape", "channel_dtype",
        "ll_shape", "n_total_blocks", "n_embedding_blocks", "n_unused_blocks",
        "n_embedding_coefficients", "block_size", "coeff_position",
        "time_dwt_seconds", "time_dct_seconds", "time_total_seconds",
    ]
    for k in scalar_keys:
        if k in stats:
            v = stats[k]
            flat[k] = str(v) if isinstance(v, (tuple, list)) else v

    # Metrik rekonstruksi
    rm = stats.get("reconstruction_metrics", {})
    flat["roundtrip_mse"] = rm.get("mse", None)
    flat["roundtrip_psnr_db"] = rm.get("psnr_db", None)
    flat["roundtrip_max_abs_error"] = rm.get("max_abs_error", None)

    # Statistik kanal
    cs = stats.get("channel_stats", {})
    for k in ("min", "max", "mean", "median", "std", "variance"):
        flat[f"channel_{k}"] = cs.get(k, None)

    # Statistik sub-band DWT
    ds = stats.get("dwt_statistics", {})
    for sb in ("LL", "LH", "HL", "HH"):
        if sb in ds:
            s = ds[sb]
            for k in ("min", "max", "mean", "std", "energy", "percent_energy"):
                flat[f"dwt_{sb}_{k}"] = s.get(k, None)

    rows.append(flat)
    return rows


def export_statistics_csv(
    stats: Dict[str, Any],
    output_path: Optional[PathLike] = None,
    channel_name: str = "unknown",
) -> Path:
    """
    Mengekspor statistik hybrid ke CSV di outputs/metrics/.

    Args:
        stats       : dict dari calculate_hybrid_statistics.
        output_path : path file CSV. Jika None, dibuat otomatis di config.OUTPUT_METRICS_DIR.
        channel_name: nama kanal (untuk nama file otomatis).

    Returns:
        Path file CSV yang disimpan.

    Raises:
        ValueError: stats kosong.
    """
    if not stats:
        raise ValueError("stats kosong, tidak ada yang diekspor.")

    if output_path is None:
        metrics_dir = Path(config.OUTPUT_METRICS_DIR)
        metrics_dir.mkdir(parents=True, exist_ok=True)
        output_path = metrics_dir / f"transform_stats_{channel_name}.csv"
    else:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

    rows = _flatten_stats_to_rows(stats, prefix=channel_name)

    if not rows:
        raise ValueError("Tidak ada baris yang dapat diekspor.")

    fieldnames = list(rows[0].keys())
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    logger.info("Statistik disimpan ke: %s", output_path)
    return output_path


def export_dwt_statistics_csv(
    dwt_stats: Dict[str, Any],
    channel_name: str = "unknown",
    output_path: Optional[PathLike] = None,
) -> Path:
    """
    Mengekspor statistik DWT sub-band ke CSV.

    Args:
        dwt_stats   : dict dari calculate_dwt_statistics.
        channel_name: nama kanal.
        output_path : path file CSV. Jika None, dibuat otomatis.

    Returns:
        Path file CSV.
    """
    if output_path is None:
        metrics_dir = Path(config.OUTPUT_METRICS_DIR)
        metrics_dir.mkdir(parents=True, exist_ok=True)
        output_path = metrics_dir / f"dwt_stats_{channel_name}.csv"
    else:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    for sb in ("LL", "LH", "HL", "HH"):
        if sb not in dwt_stats:
            continue
        s = dwt_stats[sb]
        row = {
            "channel": channel_name,
            "subband": sb,
            "shape": str(s.get("shape", "")),
            "n_elements": s.get("n_elements", ""),
            "min": s.get("min", ""),
            "max": s.get("max", ""),
            "mean": s.get("mean", ""),
            "median": s.get("median", ""),
            "std": s.get("std", ""),
            "variance": s.get("variance", ""),
            "energy": s.get("energy", ""),
            "percent_energy": s.get("percent_energy", ""),
        }
        rows.append(row)

    if not rows:
        raise ValueError("Tidak ada sub-band dalam dwt_stats.")

    fieldnames = list(rows[0].keys())
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    logger.info("Statistik DWT disimpan ke: %s", output_path)
    return output_path


def export_all_channels_statistics_csv(
    all_stats: Dict[str, Dict[str, Any]],
    output_path: Optional[PathLike] = None,
) -> Path:
    """
    Mengekspor statistik seluruh kanal (R,G,B,Y,Cb,Cr) ke satu file CSV.

    Args:
        all_stats  : dict {channel_name: hybrid_stats_dict}.
        output_path: path file CSV. Jika None, dibuat otomatis.

    Returns:
        Path file CSV.
    """
    if output_path is None:
        metrics_dir = Path(config.OUTPUT_METRICS_DIR)
        metrics_dir.mkdir(parents=True, exist_ok=True)
        output_path = metrics_dir / "transform_stats_all_channels.csv"
    else:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

    all_rows: List[Dict[str, Any]] = []
    for ch_name, stats in all_stats.items():
        rows = _flatten_stats_to_rows(stats, prefix=ch_name)
        all_rows.extend(rows)

    if not all_rows:
        raise ValueError("all_stats kosong.")

    # Gabungkan semua field
    all_keys: List[str] = []
    seen: set = set()
    for row in all_rows:
        for k in row.keys():
            if k not in seen:
                all_keys.append(k)
                seen.add(k)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=all_keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_rows)

    logger.info("Statistik semua kanal disimpan ke: %s", output_path)
    return output_path
