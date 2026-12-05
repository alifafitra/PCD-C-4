"""Statistik proses embedding dan extraction QIM serta perhitungan Bit Error Rate (BER)."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np

logger = logging.getLogger(__name__)


# Validasi
def _validate_binary_array(arr: np.ndarray, name: str) -> None:
    if not isinstance(arr, np.ndarray):
        raise TypeError(
            f"{name} harus np.ndarray, diterima {type(arr).__name__}."
        )
    if arr.ndim == 0 or arr.size == 0:
        raise ValueError(f"{name} tidak boleh kosong atau skalar.")
    unique_vals = np.unique(arr)
    invalid = np.setdiff1d(unique_vals, np.array([0, 1]))
    if invalid.size > 0:
        raise ValueError(
            f"{name} hanya boleh bernilai 0 atau 1, "
            f"ditemukan nilai lain: {invalid.tolist()}."
        )


def _validate_coefficients_pair(
    original: np.ndarray,
    modified: np.ndarray,
) -> None:
    for arr, name in [(original, "original_coefficients"), (modified, "modified_coefficients")]:
        if not isinstance(arr, np.ndarray):
            raise TypeError(
                f"{name} harus np.ndarray, diterima {type(arr).__name__}."
            )
        if arr.size == 0:
            raise ValueError(f"{name} tidak boleh kosong.")
        if arr.ndim == 0:
            raise ValueError(f"{name} tidak boleh skalar.")

    if original.shape != modified.shape:
        raise ValueError(
            f"Shape original_coefficients {original.shape} "
            f"tidak sama dengan modified_coefficients {modified.shape}."
        )


# Statistik Embedding
def compute_embedding_statistics(
    original_coefficients: np.ndarray,
    modified_coefficients: np.ndarray,
    watermark_binary: Optional[np.ndarray] = None,
    delta: Optional[float] = None,
) -> Dict[str, Any]:
    """Menghitung statistik perubahan koefisien DCT akibat QIM embedding."""
    _validate_coefficients_pair(original_coefficients, modified_coefficients)

    orig = original_coefficients.astype(np.float64).ravel()
    mod = modified_coefficients.astype(np.float64).ravel()

    n_coefficients = orig.size
    diff = mod - orig
    abs_diff = np.abs(diff)

    changed_mask = abs_diff > 1e-10
    n_changed = int(np.sum(changed_mask))

    mean_abs_change = float(np.mean(abs_diff))

    if n_changed > 0:
        min_abs_change = float(np.min(abs_diff[changed_mask]))
        max_abs_change = float(np.max(abs_diff[changed_mask]))
    else:
        min_abs_change = 0.0
        max_abs_change = 0.0

    total_abs_change = float(np.sum(abs_diff))
    percent_changed = 100.0 * n_changed / n_coefficients if n_coefficients > 0 else 0.0

    n_bits = int(watermark_binary.size) if watermark_binary is not None else n_coefficients

    stats: Dict[str, Any] = {
        "n_bits_watermark": n_bits,
        "n_coefficients_used": n_coefficients,
        "n_coefficients_changed": n_changed,
        "mean_abs_change": mean_abs_change,
        "min_abs_change": min_abs_change,
        "max_abs_change": max_abs_change,
        "total_abs_change": total_abs_change,
        "percent_coefficients_changed": percent_changed,
        "delta": float(delta) if delta is not None else None,
        "watermark_shape": original_coefficients.shape,
    }

    logger.debug(
        "compute_embedding_statistics: %d/%d koefisien berubah (%.1f%%), "
        "mean_abs_change=%.4f.",
        n_changed, n_coefficients, percent_changed, mean_abs_change,
    )

    return stats


# Statistik Extraction
def compute_extraction_statistics(
    watermark_recovered: np.ndarray,
    watermark_original: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Menghitung statistik hasil ekstraksi watermark serta BER dan akurasi jika watermark asli tersedia."""
    _validate_binary_array(watermark_recovered, "watermark_recovered")

    n_bits = int(watermark_recovered.size)
    n_zeros = int(np.sum(watermark_recovered == 0))
    n_ones = int(np.sum(watermark_recovered == 1))

    stats: Dict[str, Any] = {
        "n_bits_extracted": n_bits,
        "watermark_shape": watermark_recovered.shape,
        "n_bits_zero": n_zeros,
        "n_bits_one": n_ones,
    }

    if watermark_original is not None:
        _validate_binary_array(watermark_original, "watermark_original")

        shapes_match = watermark_original.shape == watermark_recovered.shape
        stats["original_shape"] = watermark_original.shape
        stats["shapes_match"] = shapes_match

        if not shapes_match:
            raise ValueError(
                f"compute_extraction_statistics: shape watermark asli "
                f"{watermark_original.shape} tidak sama dengan watermark hasil "
                f"{watermark_recovered.shape}."
            )
        flat_orig = watermark_original.ravel()
        flat_recv = watermark_recovered.ravel()
        n_compare = n_bits

        wrong_bits = np.sum(flat_orig != flat_recv)
        n_wrong = int(wrong_bits)
        n_correct = int(n_compare - n_wrong)
        ber = float(n_wrong) / float(n_compare) if n_compare > 0 else 0.0
        accuracy_pct = 100.0 * n_correct / n_compare if n_compare > 0 else 0.0

        stats["n_bits_correct"] = n_correct
        stats["n_bits_wrong"] = n_wrong
        stats["ber"] = ber
        stats["accuracy_percent"] = accuracy_pct

        logger.debug(
            "compute_extraction_statistics: BER=%.4f (%.2f%% akurasi), "
            "%d/%d bit benar.",
            ber, accuracy_pct, n_correct, n_compare,
        )
    else:
        logger.debug(
            "compute_extraction_statistics: watermark_original tidak diberikan, "
            "BER tidak dihitung."
        )

    return stats


# Ringkasan Statistik
def compute_full_watermark_statistics(
    original_coefficients: np.ndarray,
    modified_coefficients: np.ndarray,
    watermark_original: np.ndarray,
    watermark_recovered: np.ndarray,
    delta: Optional[float] = None,
) -> Dict[str, Any]:
    """Menggabungkan statistik embedding, extraction, dan ringkasannya."""
    emb_stats = compute_embedding_statistics(
        original_coefficients=original_coefficients,
        modified_coefficients=modified_coefficients,
        watermark_binary=watermark_original,
        delta=delta,
    )

    ext_stats = compute_extraction_statistics(
        watermark_recovered=watermark_recovered,
        watermark_original=watermark_original,
    )

    summary: Dict[str, Any] = {
        "ber": ext_stats.get("ber", None),
        "accuracy_percent": ext_stats.get("accuracy_percent", None),
        "n_bits_watermark": emb_stats["n_bits_watermark"],
        "n_coefficients_changed": emb_stats["n_coefficients_changed"],
        "percent_coefficients_changed": emb_stats["percent_coefficients_changed"],
        "mean_abs_change": emb_stats["mean_abs_change"],
        "delta": emb_stats.get("delta"),
    }

    return {
        "embedding": emb_stats,
        "extraction": ext_stats,
        "summary": summary,
    }
