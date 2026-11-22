"""
qim_embedding.py - QIM Embedding untuk watermarking Hybrid DWT-DCT (Package 03).

Tanggung jawab modul:
    * Menerima koefisien DCT hasil Hybrid DWT-DCT dari prepare_embedding_coefficients().
    * Menerima watermark biner (32, 32) uint8 {0, 1} hasil preprocessing.
    * Menyisipkan setiap bit watermark ke satu koefisien DCT menggunakan QIM.
    * Mengembalikan koefisien yang telah dimodifikasi (32, 32) float64.
    * Mengembalikan metadata minimal yang dibutuhkan untuk extraction dan statistik.

Metode QIM (Dither Modulation — Uniform Scalar QIM):
    Embedding:
        q0(x) = Δ · round(x / Δ)              → kuantisasi untuk bit 0
        q1(x) = Δ · round(x / Δ - 0.5) + Δ/2 → kuantisasi untuk bit 1

    Secara ringkas, untuk bit b ∈ {0, 1}:
        x_hat = Δ · floor(x / Δ + 0.5 - b/2) + b · Δ / 2

    Extraction (blind):
        b_hat = round(y / (Δ/2)) mod 2

    dimana:
        x   = koefisien DCT asli
        Δ   = quantization step (delta), parameter yang dapat diatur
        b   = bit watermark yang akan disisipkan (0 atau 1)
        x_hat = koefisien termodifikasi
        y   = koefisien yang diekstraksi dari citra ter-watermark

Ketentuan batasan:
    * Modul ini TIDAK membaca file citra.
    * Modul ini TIDAK melakukan preprocessing, DWT, atau DCT.
    * Modul ini TIDAK mengubah citra host secara langsung.
    * Semua operasi dilakukan pada domain koefisien transformasi.

Kompatibilitas:
    * Input  selected_coefficients : (32, 32) float64 — dari prepare_embedding_coefficients().
    * Input  watermark_binary      : (32, 32) uint8 {0, 1} — dari preprocess_watermark().
    * Output modified_coefficients : (32, 32) float64 — untuk reconstruct_from_embedding_coefficients().

Dependencies:
    numpy
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import numpy as np

try:
    import config as _config
    DEFAULT_DELTA: float = float(_config.QIM_DELTA)
except (ImportError, AttributeError):
    DEFAULT_DELTA: float = 30.0  # fallback jika config tidak tersedia

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Konstanta
# ---------------------------------------------------------------------------
_MIN_DELTA: float = 1e-6      # batas bawah delta untuk mencegah pembagian nol


# ===========================================================================
# Fungsi pembantu internal
# ===========================================================================

def _validate_coefficients(
    coefficients: np.ndarray,
    name: str = "coefficients",
) -> None:
    """Validasi array koefisien DCT yang akan digunakan embedding/extraction."""
    if not isinstance(coefficients, np.ndarray):
        raise TypeError(
            f"{name} harus np.ndarray, diterima {type(coefficients).__name__}."
        )
    if coefficients.ndim != 2:
        raise ValueError(
            f"{name} harus 2D (H, W), diterima shape {coefficients.shape}."
        )
    if coefficients.size == 0:
        raise ValueError(f"{name} tidak boleh kosong.")
    if not np.issubdtype(coefficients.dtype, np.floating):
        # Coba konversi; jika gagal biarkan mekanisme embedding yang menangani
        pass
    if np.issubdtype(coefficients.dtype, np.floating) and not np.isfinite(coefficients).all():
        raise ValueError(f"{name} mengandung NaN atau Inf.")


def _validate_watermark_binary(watermark: np.ndarray) -> None:
    """Validasi watermark biner sesuai kontrak preprocessing.py."""
    if not isinstance(watermark, np.ndarray):
        raise TypeError(
            f"watermark_binary harus np.ndarray, diterima {type(watermark).__name__}."
        )
    if watermark.ndim != 2:
        raise ValueError(
            f"watermark_binary harus 2D, diterima shape {watermark.shape}."
        )
    if watermark.size == 0:
        raise ValueError("watermark_binary tidak boleh kosong.")
    unique_vals = np.unique(watermark)
    invalid = np.setdiff1d(unique_vals, np.array([0, 1], dtype=watermark.dtype))
    if invalid.size > 0:
        raise ValueError(
            f"watermark_binary hanya boleh bernilai 0 atau 1, "
            f"ditemukan nilai lain: {invalid.tolist()}."
        )


def _validate_delta(delta: float) -> None:
    """Validasi parameter quantization step."""
    if not isinstance(delta, (int, float)):
        raise TypeError(
            f"delta harus numerik (int atau float), diterima {type(delta).__name__}."
        )
    if delta <= 0:
        raise ValueError(
            f"delta harus bernilai positif, diterima {delta}. "
            f"Nilai delta yang terlalu kecil akan mengakibatkan perubahan koefisien "
            f"yang tidak berarti."
        )
    if delta < _MIN_DELTA:
        raise ValueError(
            f"delta terlalu kecil ({delta}). Nilai minimum adalah {_MIN_DELTA}."
        )


# ===========================================================================
# A. Embedding QIM — Fungsi Utama
# ===========================================================================

def embed_watermark_qim(
    selected_coefficients: np.ndarray,
    watermark_binary: np.ndarray,
    delta: float = DEFAULT_DELTA,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Menyisipkan watermark biner ke koefisien DCT menggunakan QIM.

    Rumus embedding (Uniform Scalar QIM / Dither Modulation):
        Untuk bit b ∈ {0, 1}:
            x_hat = Δ · floor(x / Δ + 0.5 - b/2) + b · Δ / 2

        Ekuivalen dengan:
            bit 0 → x_hat = Δ · round(x / Δ)              (kuantisasi ke grid genap)
            bit 1 → x_hat = Δ · round(x / Δ - 0.5) + Δ/2 (kuantisasi ke grid ganjil)

    Properti: extraction bersifat BLIND — tidak membutuhkan koefisien asli.

    Args:
        selected_coefficients : ndarray (wm_H, wm_W) float64.
                                Koefisien DCT dari prepare_embedding_coefficients().
                                Dimensi harus sama dengan watermark_binary.
        watermark_binary      : ndarray (wm_H, wm_W) uint8, nilai hanya {0, 1}.
                                Hasil preprocess_watermark() dari preprocessing.py.
        delta                 : quantization step (Δ > 0). Nilai lebih besar
                                menghasilkan watermark lebih robust tetapi kualitas
                                citra lebih rendah.
                                Default: 30.0

    Returns:
        (modified_coefficients, embedding_info)

        modified_coefficients : ndarray (wm_H, wm_W) float64.
                                Koefisien yang telah dimodifikasi QIM.
                                → langsung dikirim ke reconstruct_from_embedding_coefficients().

        embedding_info : dict berisi metadata embedding:
            'delta'              : float — quantization step yang digunakan.
            'watermark_shape'    : tuple — (wm_H, wm_W) watermark yang disisipkan.
            'n_bits_embedded'    : int   — jumlah bit yang berhasil disisipkan.
            'n_coefficients_used': int   — jumlah koefisien yang digunakan.
            'original_coefficients': ndarray (wm_H, wm_W) — salinan koefisien sebelum embedding.

    Raises:
        TypeError : input bukan ndarray atau delta bukan numerik.
        ValueError: dimensi tidak cocok, watermark mengandung nilai selain 0/1,
                    delta tidak valid, atau kapasitas tidak mencukupi.

    Contoh penggunaan:
        # Dari pipeline utama (main/experiment_runner):
        coeffs, ctx = prepare_embedding_coefficients(channel)
        watermark = preprocess_watermark(wm_image)
        modified, info = embed_watermark_qim(coeffs, watermark, delta=30.0)
        channel_wm = reconstruct_from_embedding_coefficients(ctx, modified)
    """
    # --- Validasi input ---
    _validate_coefficients(selected_coefficients, "selected_coefficients")
    _validate_watermark_binary(watermark_binary)
    _validate_delta(delta)

    # --- Periksa kesesuaian dimensi ---
    if selected_coefficients.shape != watermark_binary.shape:
        raise ValueError(
            f"Dimensi selected_coefficients {selected_coefficients.shape} "
            f"tidak cocok dengan watermark_binary {watermark_binary.shape}. "
            f"Pastikan watermark sudah diproses ke ukuran yang sesuai dengan "
            f"kapasitas koefisien yang tersedia."
        )

    n_capacity = selected_coefficients.size
    n_bits = watermark_binary.size

    # --- Periksa kapasitas (1 koefisien = 1 bit) ---
    if n_bits > n_capacity:
        raise ValueError(
            f"Kapasitas koefisien ({n_capacity} koefisien) tidak mencukupi "
            f"untuk menyisipkan {n_bits} bit watermark. "
            f"Kurangi ukuran watermark atau tingkatkan ukuran citra host."
        )

    if n_bits < n_capacity:
        logger.warning(
            "Jumlah bit watermark (%d) lebih sedikit dari kapasitas koefisien (%d). "
            "Hanya %d koefisien pertama yang akan dimodifikasi.",
            n_bits, n_capacity, n_bits,
        )

    # --- Konversi ke float64 ---
    coeffs = selected_coefficients.astype(np.float64)
    wm_bits = watermark_binary.astype(np.float64)  # 0.0 atau 1.0

    # --- Simpan koefisien asli sebelum modifikasi ---
    original_coefficients = coeffs.copy()

    # --- QIM Embedding ---
    # Rumus: x_hat = Δ · floor(x / Δ + 0.5 - b/2) + b · Δ / 2
    # Untuk b=0: x_hat = Δ · floor(x/Δ + 0.5) = Δ · round(x/Δ)
    # Untuk b=1: x_hat = Δ · floor(x/Δ) + Δ/2  = Δ · (round(x/Δ - 0.5) + 0.5)
    modified_coefficients = delta * np.floor(
        coeffs / delta + 0.5 - wm_bits / 2.0
    ) + wm_bits * (delta / 2.0)

    # --- Susun metadata embedding ---
    embedding_info: Dict[str, Any] = {
        "delta": float(delta),
        "watermark_shape": watermark_binary.shape,
        "n_bits_embedded": int(n_bits),
        "n_coefficients_used": int(n_capacity),
        "original_coefficients": original_coefficients,
    }

    logger.debug(
        "embed_watermark_qim: delta=%.2f, shape=%s, %d bit disisipkan ke %d koefisien.",
        delta, watermark_binary.shape, n_bits, n_capacity,
    )

    return modified_coefficients, embedding_info


# ===========================================================================
# B. Fungsi Utilitas: Konversi Watermark ke Biner (Opsional / Fallback)
# ===========================================================================

def to_binary_watermark(
    watermark: np.ndarray,
    threshold: Optional[float] = None,
    white_is_one: bool = True,
) -> np.ndarray:
    """
    Mengonversi watermark grayscale menjadi biner {0, 1} uint8.

    CATATAN: Fungsi ini hanya sebagai fallback jika watermark belum di-preprocess
    oleh preprocessing.preprocess_watermark(). Sebaiknya gunakan fungsi
    preprocess_watermark() dari preprocessing.py yang sudah menggunakan Otsu.

    Args:
        watermark   : ndarray 2D (H, W), nilai intensitas piksel (uint8 atau float).
        threshold   : nilai ambang batas. Jika None, digunakan nilai tengah
                      (127.5 untuk uint8, atau (min+max)/2 untuk float).
        white_is_one: True → piksel terang (di atas threshold) menjadi 1 (default).
                      False → piksel gelap menjadi 1.

    Returns:
        ndarray (H, W) uint8, nilai hanya {0, 1}.

    Raises:
        ValueError: watermark bukan 2D atau kosong.
    """
    if not isinstance(watermark, np.ndarray) or watermark.ndim != 2:
        raise ValueError(
            f"watermark harus ndarray 2D, diterima shape "
            f"{getattr(watermark, 'shape', '?')}."
        )
    if watermark.size == 0:
        raise ValueError("watermark tidak boleh kosong.")

    wm_float = watermark.astype(np.float64)

    if threshold is None:
        # Gunakan nilai tengah range aktual
        thr = (wm_float.min() + wm_float.max()) / 2.0
    else:
        thr = float(threshold)

    bright = wm_float > thr

    if white_is_one:
        binary = bright.astype(np.uint8)
    else:
        binary = (~bright).astype(np.uint8)

    logger.debug(
        "to_binary_watermark: threshold=%.2f, shape=%s, "
        "jumlah bit-1=%d, bit-0=%d.",
        thr, watermark.shape,
        int(binary.sum()), int((1 - binary).sum()),
    )
    return binary
