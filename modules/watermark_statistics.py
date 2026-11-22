"""
watermark_statistics.py - Statistik QIM Embedding & Extraction (Package 03).

Tanggung jawab modul:
    * Menghitung statistik yang berkaitan dengan proses embedding QIM.
    * Menghitung statistik yang berkaitan dengan proses extraction QIM.
    * Menghitung Bit Error Rate (BER) antara watermark asli dan hasil ekstraksi.

Statistik yang dihitung:
    Embedding:
        1.  Jumlah bit watermark yang akan disisipkan.
        2.  Jumlah koefisien yang digunakan.
        3.  Jumlah koefisien yang berubah akibat embedding.
        4.  Rata-rata nilai absolut perubahan koefisien.
        5.  Perubahan koefisien minimum.
        6.  Perubahan koefisien maksimum.
        7.  Total perubahan koefisien (L1-norm perubahan).
        8.  Persentase koefisien yang berubah.
    Extraction:
        9.  Jumlah bit watermark yang berhasil diekstraksi.
    Perbandingan (jika watermark asli tersedia):
        10. Jumlah bit yang benar.
        11. Jumlah bit yang salah.
        12. Bit Error Rate (BER).
        13. Akurasi bit (%).

Ketentuan batasan:
    * Modul ini TIDAK menghitung PSNR, SSIM, atau evaluasi kualitas citra.
    * Modul ini TIDAK menghitung robustness terhadap serangan (itu Package 04/05).
    * Modul ini TIDAK melakukan embedding atau extraction — hanya analisis statistik.

Dependencies:
    numpy
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import numpy as np

logger = logging.getLogger(__name__)


# ===========================================================================
# Fungsi pembantu internal
# ===========================================================================

def _validate_binary_array(arr: np.ndarray, name: str) -> None:
    """Validasi array biner {0, 1}."""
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
    """Validasi pasangan koefisien asli dan termodifikasi."""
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


# ===========================================================================
# A. Statistik Embedding
# ===========================================================================

def compute_embedding_statistics(
    original_coefficients: np.ndarray,
    modified_coefficients: np.ndarray,
    watermark_binary: Optional[np.ndarray] = None,
    delta: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Menghitung statistik perubahan koefisien akibat proses QIM embedding.

    Args:
        original_coefficients: ndarray (wm_H, wm_W) float64.
                                Koefisien DCT sebelum embedding.
                                Tersedia di embedding_info['original_coefficients']
                                yang dikembalikan oleh embed_watermark_qim().
        modified_coefficients: ndarray (wm_H, wm_W) float64.
                                Koefisien DCT setelah embedding (output embed_watermark_qim()).
        watermark_binary     : ndarray (wm_H, wm_W) uint8 {0,1}, opsional.
                                Jika diberikan, jumlah bit yang disisipkan dihitung dari sini.
        delta                : float, opsional. Quantization step yang digunakan.
                                Disertakan dalam output jika diberikan.

    Returns:
        dict berisi:
            'n_bits_watermark'          : int   — jumlah bit watermark yang disisipkan.
            'n_coefficients_used'       : int   — jumlah koefisien yang digunakan.
            'n_coefficients_changed'    : int   — jumlah koefisien yang berubah.
            'mean_abs_change'           : float — rata-rata |perubahan koefisien|.
            'min_abs_change'            : float — perubahan absolut minimum (di antara yang berubah).
            'max_abs_change'            : float — perubahan absolut maksimum.
            'total_abs_change'          : float — total perubahan (L1-norm selisih).
            'percent_coefficients_changed': float — persentase koefisien yang berubah (%).
            'delta'                     : float atau None — quantization step (jika diberikan).
            'watermark_shape'           : tuple — (wm_H, wm_W).

    Raises:
        TypeError / ValueError: input tidak valid atau dimensi tidak cocok.
    """
    _validate_coefficients_pair(original_coefficients, modified_coefficients)

    orig = original_coefficients.astype(np.float64).ravel()
    mod = modified_coefficients.astype(np.float64).ravel()

    n_coefficients = orig.size
    diff = mod - orig
    abs_diff = np.abs(diff)

    # Koefisien yang berubah (toleransi numerik kecil untuk floating point)
    changed_mask = abs_diff > 1e-10
    n_changed = int(np.sum(changed_mask))

    # Rata-rata perubahan absolut (semua koefisien, termasuk yang tidak berubah)
    mean_abs_change = float(np.mean(abs_diff))

    # Min/max hanya dari koefisien yang benar-benar berubah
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


# ===========================================================================
# B. Statistik Extraction
# ===========================================================================

def compute_extraction_statistics(
    watermark_recovered: np.ndarray,
    watermark_original: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Menghitung statistik hasil extraction watermark, termasuk BER jika
    watermark asli tersedia.

    Bit Error Rate (BER):
        BER = jumlah bit yang salah / total bit watermark

        BER = 0.0  → extraction sempurna (semua bit benar).
        BER = 0.5  → random (tidak ada informasi yang dapat diekstraksi).
        BER = 1.0  → semua bit terbalik.

    Args:
        watermark_recovered : ndarray (wm_H, wm_W) uint8 {0, 1}.
                              Watermark hasil ekstraksi dari extract_watermark_qim().
        watermark_original  : ndarray (wm_H, wm_W) uint8 {0, 1}, opsional.
                              Watermark asli sebelum embedding. Jika None, BER
                              tidak dihitung (hanya statistik dasar).

    Returns:
        dict berisi:
            'n_bits_extracted'   : int   — jumlah bit yang diekstraksi.
            'watermark_shape'    : tuple — (wm_H, wm_W) watermark hasil ekstraksi.
            'n_bits_zero'        : int   — jumlah bit bernilai 0 dalam watermark hasil.
            'n_bits_one'         : int   — jumlah bit bernilai 1 dalam watermark hasil.

            Jika watermark_original diberikan (tidak None):
            'n_bits_correct'     : int   — jumlah bit yang benar.
            'n_bits_wrong'       : int   — jumlah bit yang salah.
            'ber'                : float — Bit Error Rate [0.0, 1.0].
            'accuracy_percent'   : float — akurasi bit (%).
            'original_shape'     : tuple — shape watermark asli.
            'shapes_match'       : bool  — apakah shape asli dan hasil sama.

    Raises:
        TypeError / ValueError: input tidak valid.
    """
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
            logger.warning(
                "compute_extraction_statistics: shape watermark asli %s "
                "berbeda dengan watermark hasil %s. BER dihitung pada "
                "elemen yang dapat dibandingkan.",
                watermark_original.shape, watermark_recovered.shape,
            )
            # Ambil minimum elemen untuk perbandingan
            flat_orig = watermark_original.ravel()
            flat_recv = watermark_recovered.ravel()
            n_compare = min(len(flat_orig), len(flat_recv))
            flat_orig = flat_orig[:n_compare]
            flat_recv = flat_recv[:n_compare]
        else:
            flat_orig = watermark_original.ravel()
            flat_recv = watermark_recovered.ravel()
            n_compare = n_bits

        # Hitung BER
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


# ===========================================================================
# C. Ringkasan Statistik Lengkap (Embedding + Extraction)
# ===========================================================================

def compute_full_watermark_statistics(
    original_coefficients: np.ndarray,
    modified_coefficients: np.ndarray,
    watermark_original: np.ndarray,
    watermark_recovered: np.ndarray,
    delta: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Menghitung statistik lengkap: embedding + extraction dalam satu panggilan.

    Fungsi ini menggabungkan compute_embedding_statistics() dan
    compute_extraction_statistics() untuk kemudahan penggunaan pipeline.

    Args:
        original_coefficients: ndarray (wm_H, wm_W) float64 — koefisien sebelum embedding.
        modified_coefficients : ndarray (wm_H, wm_W) float64 — koefisien setelah embedding.
        watermark_original    : ndarray (wm_H, wm_W) uint8 {0, 1} — watermark asli.
        watermark_recovered   : ndarray (wm_H, wm_W) uint8 {0, 1} — watermark hasil ekstraksi.
        delta                 : float, opsional — quantization step yang digunakan.

    Returns:
        dict berisi gabungan semua statistik:
            'embedding' : dict dari compute_embedding_statistics().
            'extraction': dict dari compute_extraction_statistics().
            'summary'   : dict ringkasan cepat:
                'ber'                        : float — Bit Error Rate.
                'accuracy_percent'           : float — Akurasi bit (%).
                'n_bits_watermark'           : int   — total bit watermark.
                'n_coefficients_changed'     : int   — koefisien yang berubah.
                'percent_coefficients_changed': float — persentase koefisien berubah.
                'mean_abs_change'            : float — rata-rata perubahan absolut.
                'delta'                      : float atau None.

    Raises:
        TypeError / ValueError: input tidak valid.
    """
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
