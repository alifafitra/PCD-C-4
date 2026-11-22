"""
image_statistics.py - Statistik dasar citra input (Anggota 1).

Definisi:
    * min, max, mean : atas seluruh nilai piksel (untuk citra 3 channel = semua channel digabung).
    * std, variance  : STANDAR DEVIASI/VARIANSI POPULASI (ddof=0), float64.
    * num_pixels     : H x W (jumlah posisi piksel), num_values : jumlah seluruh elemen array.
"""
import csv
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np

from modules.color_conversion import rgb_to_ycbcr, split_rgb, split_ycbcr
from modules.preprocessing import validate_binary_watermark

PathLike = Union[str, Path]


def compute_basic_stats(array: np.ndarray, name: str = "") -> Dict:
    """Statistik dasar satu array (citra penuh atau satu channel)."""
    a = np.asarray(array)
    if a.ndim < 2 or a.size == 0:
        raise ValueError("Array statistik harus minimal 2D dan tidak kosong")
    a64 = a.astype(np.float64)
    return {
        "name": name,
        "shape": tuple(a.shape),
        "dtype": str(a.dtype),
        "height": int(a.shape[0]),
        "width": int(a.shape[1]),
        "num_pixels": int(a.shape[0] * a.shape[1]),
        "num_values": int(a.size),
        "min": float(a64.min()),
        "max": float(a64.max()),
        "mean": float(a64.mean()),
        "std": float(a64.std()),
        "variance": float(a64.var()),
    }


def compute_host_statistics(rgb: np.ndarray, ycbcr: Optional[np.ndarray] = None) -> Dict[str, Dict]:
    """
    Statistik host untuk 8 entri: "RGB", "R", "G", "B", "YCbCr", "Y", "Cb", "Cr".
    `ycbcr` dihitung dari `rgb` bila tidak diberikan.
    """
    if ycbcr is None:
        ycbcr = rgb_to_ycbcr(rgb)
    r, g, b = split_rgb(rgb)
    y, cb, cr = split_ycbcr(ycbcr)
    return {
        "RGB": compute_basic_stats(rgb, "RGB"),
        "R": compute_basic_stats(r, "R"),
        "G": compute_basic_stats(g, "G"),
        "B": compute_basic_stats(b, "B"),
        "YCbCr": compute_basic_stats(ycbcr, "YCbCr"),
        "Y": compute_basic_stats(y, "Y"),
        "Cb": compute_basic_stats(cb, "Cb"),
        "Cr": compute_basic_stats(cr, "Cr"),
    }


def compute_watermark_statistics(wm: np.ndarray) -> Dict:
    """Statistik watermark biner (32, 32): ukuran, jumlah dan persentase piksel 0 dan 1."""
    validate_binary_watermark(wm)
    total = int(wm.size)
    n1 = int(np.count_nonzero(wm == 1))
    n0 = total - n1
    return {
        "shape": tuple(wm.shape),
        "dtype": str(wm.dtype),
        "height": int(wm.shape[0]),
        "width": int(wm.shape[1]),
        "num_pixels": total,
        "count_0": n0,
        "count_1": n1,
        "percent_0": 100.0 * n0 / total,
        "percent_1": 100.0 * n1 / total,
    }


# ----------------------------------------------------------------------- CSV
_YCBCR_COMPONENTS = {"YCbCr", "Y", "Cb", "Cr"}


def host_statistics_to_rows(stats: Dict[str, Dict], image_name: str) -> List[Dict]:
    """Ubah hasil compute_host_statistics() menjadi baris-baris datar siap CSV."""
    rows = []
    for comp, s in stats.items():
        rows.append({
            "image": image_name,
            "color_space": "YCbCr" if comp in _YCBCR_COMPONENTS else "RGB",
            "component": "ALL" if comp in ("RGB", "YCbCr") else comp,
            "height": s["height"], "width": s["width"], "num_pixels": s["num_pixels"],
            "dtype": s["dtype"],
            "min": s["min"], "max": s["max"], "mean": s["mean"],
            "std": s["std"], "variance": s["variance"],
        })
    return rows


def watermark_statistics_to_row(stats: Dict, watermark_name: str) -> Dict:
    """Ubah hasil compute_watermark_statistics() menjadi satu baris CSV."""
    row = {"watermark": watermark_name}
    row.update({k: v for k, v in stats.items() if k != "shape"})
    row["shape"] = "x".join(str(d) for d in stats["shape"])
    return row


def save_rows_csv(rows: List[Dict], path: PathLike) -> Path:
    """Simpan daftar dict ke CSV (UTF-8, header dari kunci baris pertama). Folder dibuat otomatis."""
    if not rows:
        raise ValueError("Tidak ada baris untuk disimpan")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return p