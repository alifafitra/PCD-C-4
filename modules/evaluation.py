"""Metrik evaluasi imperceptibility (PSNR, SSIM) dan robustness (NCC, BER)."""
from __future__ import annotations

import numbers
from typing import Dict, Optional

import numpy as np
from skimage.metrics import structural_similarity

__all__ = [
    "calculate_psnr",
    "calculate_ssim",
    "calculate_ncc",
    "calculate_ber",
    "evaluate_imperceptibility",
    "evaluate_robustness",
]

DATA_RANGE = 255.0  # Rentang piksel tetap agar perbandingan antar channel sebanding
_SSIM_WIN_SIZE = 7


# Validasi
def _check_array(arr, name: str) -> np.ndarray:
    if not isinstance(arr, np.ndarray):
        raise TypeError(f"{name} harus np.ndarray, diterima {type(arr).__name__}.")
    if arr.dtype.kind not in "iuf":
        raise TypeError(
            f"{name} harus bertipe integer atau float, diterima dtype {arr.dtype}."
        )
    if arr.ndim == 0 or arr.size == 0:
        raise ValueError(f"{name} tidak boleh kosong atau skalar.")
    return arr


def _validate_pair(a, b, name_a: str, name_b: str):
    """Memvalidasi sepasang array dan mengembalikan salinan float64."""
    _check_array(a, name_a)
    _check_array(b, name_b)
    if a.shape != b.shape:
        raise ValueError(
            f"Ukuran {name_a} {a.shape} tidak sama dengan {name_b} {b.shape}."
        )
    a64 = a.astype(np.float64)
    b64 = b.astype(np.float64)
    if not np.isfinite(a64).all():
        raise ValueError(f"{name_a} mengandung NaN atau Inf.")
    if not np.isfinite(b64).all():
        raise ValueError(f"{name_b} mengandung NaN atau Inf.")
    return a64, b64


def _check_data_range(data_range) -> float:
    if isinstance(data_range, bool) or not isinstance(data_range, numbers.Real):
        raise TypeError(f"data_range harus bilangan, diterima {type(data_range).__name__}.")
    data_range = float(data_range)
    if not np.isfinite(data_range) or data_range <= 0:
        raise ValueError(f"data_range harus positif dan finite, diterima {data_range}.")
    return data_range


def _to_binary(arr, name: str) -> np.ndarray:
    if not isinstance(arr, np.ndarray):
        raise TypeError(f"{name} harus np.ndarray, diterima {type(arr).__name__}.")
    if arr.ndim == 0 or arr.size == 0:
        raise ValueError(f"{name} tidak boleh kosong atau skalar.")
    if arr.dtype == np.bool_:
        return arr.astype(np.uint8)
    if arr.dtype.kind not in "iuf":
        raise TypeError(
            f"{name} harus bertipe bool, integer, atau float, diterima dtype {arr.dtype}."
        )
    is_binary = (arr == 0) | (arr == 1)
    if not is_binary.all():
        bad = np.unique(arr[~is_binary])
        raise ValueError(
            f"{name} hanya boleh bernilai 0 atau 1, ditemukan nilai lain: {bad.tolist()[:5]}."
        )
    return arr.astype(np.uint8)


def _is_constant(arr: np.ndarray) -> bool:
    return bool(np.all(arr == arr.flat[0]))


# PSNR
def calculate_psnr(
    original: np.ndarray,
    watermarked: np.ndarray,
    data_range: float = DATA_RANGE,
) -> float:
    data_range = _check_data_range(data_range)
    a, b = _validate_pair(original, watermarked, "original", "watermarked")
    mse = float(np.mean((a - b) ** 2))
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10((data_range ** 2) / mse))


# SSIM
def calculate_ssim(
    original: np.ndarray,
    watermarked: np.ndarray,
    data_range: float = DATA_RANGE,
) -> float:
    data_range = _check_data_range(data_range)
    a, b = _validate_pair(original, watermarked, "original", "watermarked")
    if a.ndim not in (2, 3):
        raise ValueError(
            f"SSIM mendukung array 2D (H, W) atau 3D (H, W, C); diterima ndim={a.ndim}."
        )
    if min(a.shape[:2]) < _SSIM_WIN_SIZE:
        raise ValueError(
            f"Citra terlalu kecil untuk SSIM: sisi spasial {a.shape[:2]}, minimal "
            f"{_SSIM_WIN_SIZE}x{_SSIM_WIN_SIZE} piksel (ukuran window)."
        )
    channel_axis = -1 if a.ndim == 3 else None
    return float(
        structural_similarity(a, b, data_range=data_range, channel_axis=channel_axis)
    )


# NCC
def calculate_ncc(
    original_watermark: np.ndarray,
    extracted_watermark: np.ndarray,
) -> float:
    """Menghitung zero-mean Normalized Cross-Correlation (korelasi Pearson) dalam [-1, 1]."""
    w, e = _validate_pair(original_watermark, extracted_watermark,
                          "original_watermark", "extracted_watermark")
    if _is_constant(w) or _is_constant(e):
        if _is_constant(w) and _is_constant(e) and w.flat[0] == e.flat[0]:
            return 1.0
        return float("nan")
    wc = w - w.mean()
    ec = e - e.mean()
    denominator = float(np.sqrt(np.sum(wc ** 2) * np.sum(ec ** 2)))
    ncc = float(np.sum(wc * ec) / denominator)
    return float(np.clip(ncc, -1.0, 1.0))


# BER
def calculate_ber(
    original_watermark: np.ndarray,
    extracted_watermark: np.ndarray,
) -> float:
    """Menghitung Bit Error Rate antara dua array biner {0, 1}."""
    w = _to_binary(original_watermark, "original_watermark")
    e = _to_binary(extracted_watermark, "extracted_watermark")
    if w.shape != e.shape:
        raise ValueError(
            f"Ukuran original_watermark {w.shape} tidak sama dengan "
            f"extracted_watermark {e.shape}."
        )
    return float(np.count_nonzero(w != e)) / float(w.size)


# Evaluasi Gabungan
def evaluate_imperceptibility(
    original_channel: np.ndarray,
    watermarked_channel: np.ndarray,
    original_rgb: Optional[np.ndarray] = None,
    watermarked_rgb: Optional[np.ndarray] = None,
) -> Dict[str, Optional[float]]:
    """Menghitung PSNR dan SSIM pada channel pembawa serta RGB utuh jika diberikan."""
    if (original_rgb is None) != (watermarked_rgb is None):
        raise ValueError(
            "original_rgb dan watermarked_rgb harus diberikan bersamaan atau tidak sama sekali."
        )
    result: Dict[str, Optional[float]] = {
        "PSNR_channel": calculate_psnr(original_channel, watermarked_channel),
        "SSIM_channel": calculate_ssim(original_channel, watermarked_channel),
        "PSNR_rgb": None,
        "SSIM_rgb": None,
    }
    if original_rgb is not None:
        result["PSNR_rgb"] = calculate_psnr(original_rgb, watermarked_rgb)
        result["SSIM_rgb"] = calculate_ssim(original_rgb, watermarked_rgb)
    return result


def evaluate_robustness(
    original_watermark: np.ndarray,
    extracted_watermark: np.ndarray,
    reference_channel: Optional[np.ndarray] = None,
    attacked_channel: Optional[np.ndarray] = None,
) -> Dict[str, Optional[float]]:
    """Menghitung NCC dan BER watermark, serta PSNR/SSIM pasca-serangan jika channel diberikan."""
    if (reference_channel is None) != (attacked_channel is None):
        raise ValueError(
            "reference_channel dan attacked_channel harus diberikan bersamaan "
            "atau tidak sama sekali."
        )
    result: Dict[str, Optional[float]] = {
        "NCC": calculate_ncc(original_watermark, extracted_watermark),
        "BER": calculate_ber(original_watermark, extracted_watermark),
    }
    if reference_channel is not None:
        result["PSNR_attack"] = calculate_psnr(reference_channel, attacked_channel)
        result["SSIM_attack"] = calculate_ssim(reference_channel, attacked_channel)
    return result