"""
qim_extraction.py - QIM Extraction untuk watermarking Hybrid DWT-DCT (Package 03).

Tanggung jawab modul:
    * Menerima koefisien DCT dari citra ter-watermark (hasil extract_dct_coefficients()).
    * Mengekstraksi bit watermark menggunakan aturan QIM yang sama dengan embedding.
    * Mengembalikan watermark biner (32, 32) uint8 {0, 1}.
    * Mendukung blind extraction — tidak membutuhkan citra host asli.

Metode QIM Extraction (Blind):
    Embedding menggunakan dua kuantisasi grid yang berbeda:
        Grid-0 (bit 0): {0·Δ, 1·Δ, 2·Δ, ...}
        Grid-1 (bit 1): {Δ/2, 3Δ/2, 5Δ/2, ...}

    Extraction memutuskan bit berdasarkan grid terdekat:
        b_hat = round(y / (Δ/2)) mod 2

    dimana:
        y    = koefisien DCT dari citra ter-watermark (atau citra setelah serangan)
        Δ    = quantization step yang sama dengan saat embedding
        b_hat = bit watermark hasil ekstraksi (0 atau 1)

    Pembuktian:
        Jika embedding menghasilkan x_hat pada Grid-0 → x_hat = k·Δ (k bilangan bulat)
            round(x_hat / (Δ/2)) = round(2k) = 2k → 2k mod 2 = 0 ✓
        Jika embedding menghasilkan x_hat pada Grid-1 → x_hat = (k+0.5)·Δ
            round(x_hat / (Δ/2)) = round(2k+1) = 2k+1 → (2k+1) mod 2 = 1 ✓

Ketentuan batasan:
    * Modul ini TIDAK membaca file citra.
    * Modul ini TIDAK melakukan preprocessing, DWT, atau DCT.
    * Extraction bersifat BLIND — tidak membutuhkan transform_context embedding.
    * Urutan dan dimensi koefisien HARUS identik dengan embedding.

Kompatibilitas:
    * Input  extracted_coefficients: (32, 32) float64 — dari extract_dct_coefficients().
    * Output watermark_recovered    : (32, 32) uint8 {0, 1}.

Dependencies:
    numpy
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Tuple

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
_MIN_DELTA: float = 1e-6


# ===========================================================================
# Fungsi pembantu internal
# ===========================================================================

def _validate_extracted_coefficients(
    coefficients: np.ndarray,
    name: str = "extracted_coefficients",
) -> None:
    """Validasi array koefisien yang akan diekstraksi."""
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
    if np.issubdtype(coefficients.dtype, np.floating) and not np.isfinite(coefficients).all():
        raise ValueError(f"{name} mengandung NaN atau Inf.")


def _validate_delta(delta: float) -> None:
    """Validasi parameter quantization step (identik dengan qim_embedding.py)."""
    if not isinstance(delta, (int, float)):
        raise TypeError(
            f"delta harus numerik (int atau float), diterima {type(delta).__name__}."
        )
    if delta <= 0:
        raise ValueError(
            f"delta harus bernilai positif, diterima {delta}. "
            f"Pastikan delta sama dengan nilai yang digunakan saat embedding."
        )
    if delta < _MIN_DELTA:
        raise ValueError(
            f"delta terlalu kecil ({delta}). Nilai minimum adalah {_MIN_DELTA}."
        )


# ===========================================================================
# A. Extraction QIM — Fungsi Utama
# ===========================================================================

def extract_watermark_qim(
    extracted_coefficients: np.ndarray,
    watermark_shape: Tuple[int, int],
    delta: float = DEFAULT_DELTA,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Mengekstraksi watermark biner dari koefisien DCT menggunakan QIM secara BLIND.

    Rumus extraction (Uniform Scalar QIM — Blind):
        b_hat = round(y / (Δ/2)) mod 2

    dimana:
        y    = koefisien DCT dari citra ter-watermark
        Δ    = quantization step (harus SAMA dengan nilai saat embedding)
        b_hat = bit watermark yang diekstraksi (0 atau 1)

    Properti:
        * BLIND: tidak membutuhkan citra host asli maupun koefisien asli.
        * Hanya membutuhkan parameter Δ yang sama dengan saat embedding.
        * Urutan koefisien IDENTIK dengan embedding (raster order dari extract_dct_coefficients()).

    Args:
        extracted_coefficients: ndarray (H, W) float64.
                                Koefisien DCT dari citra ter-watermark.
                                Diperoleh dari extract_dct_coefficients() (hybrid_dwt_dct.py).
                                Dimensi harus kompatibel dengan watermark_shape.
        watermark_shape       : tuple (wm_H, wm_W).
                                Dimensi watermark yang disisipkan saat embedding.
                                Harus sama dengan watermark_binary.shape saat embed_watermark_qim().
        delta                 : quantization step (Δ > 0).
                                HARUS IDENTIK dengan nilai delta saat embedding.
                                Default: 30.0

    Returns:
        (watermark_recovered, extraction_info)

        watermark_recovered : ndarray (wm_H, wm_W) uint8, nilai hanya {0, 1}.
                              Watermark hasil ekstraksi.

        extraction_info : dict berisi metadata extraction:
            'delta'              : float — quantization step yang digunakan.
            'watermark_shape'    : tuple — (wm_H, wm_W) watermark yang diekstraksi.
            'n_bits_extracted'   : int   — jumlah bit yang diekstraksi.
            'n_coefficients_used': int   — jumlah koefisien yang digunakan.

    Raises:
        TypeError : input bukan ndarray atau delta bukan numerik.
        ValueError: dimensi tidak kompatibel, delta tidak valid, atau input mengandung NaN/Inf.

    Contoh penggunaan:
        # Dari pipeline utama (main/experiment_runner):
        coeffs_wm = extract_dct_coefficients(channel_watermarked)
        wm_recovered, info = extract_watermark_qim(
            coeffs_wm,
            watermark_shape=(32, 32),
            delta=30.0,  # HARUS sama dengan nilai saat embedding
        )
    """
    # --- Validasi input ---
    _validate_extracted_coefficients(extracted_coefficients, "extracted_coefficients")
    _validate_delta(delta)

    if not (isinstance(watermark_shape, (tuple, list)) and len(watermark_shape) == 2):
        raise ValueError(
            f"watermark_shape harus tuple/list 2 elemen (wm_H, wm_W), "
            f"diterima {watermark_shape}."
        )
    wm_h, wm_w = int(watermark_shape[0]), int(watermark_shape[1])
    if wm_h < 1 or wm_w < 1:
        raise ValueError(
            f"watermark_shape harus positif, diterima ({wm_h}, {wm_w})."
        )

    n_bits_required = wm_h * wm_w
    n_coefficients_available = extracted_coefficients.size

    if n_coefficients_available < n_bits_required:
        raise ValueError(
            f"Jumlah koefisien tersedia ({n_coefficients_available}) lebih sedikit "
            f"dari bit watermark yang dibutuhkan ({n_bits_required} = {wm_h}×{wm_w}). "
            f"Pastikan watermark_shape dan parameter transformasi sama dengan saat embedding."
        )

    # --- Konversi ke float64 ---
    coeffs = extracted_coefficients.astype(np.float64)

    # --- Ambil hanya koefisien yang relevan (flat, raster order) ---
    # Jika shape cocok persis, gunakan langsung. Jika lebih besar, ambil n_bits_required pertama.
    if extracted_coefficients.shape == (wm_h, wm_w):
        # Shape sudah cocok — gunakan langsung
        coeffs_flat = coeffs.ravel()
    else:
        # Ambil n_bits_required pertama dalam raster order
        logger.info(
            "extract_watermark_qim: shape koefisien %s tidak cocok dengan "
            "watermark_shape (%d, %d). Mengambil %d koefisien pertama.",
            extracted_coefficients.shape, wm_h, wm_w, n_bits_required,
        )
        coeffs_flat = coeffs.ravel()[:n_bits_required]

    # --- QIM Extraction (Blind) ---
    # Rumus: b_hat = round(y / (Δ/2)) mod 2
    # Ini ekuivalen dengan menentukan grid mana (genap/ganjil) yang terdekat.
    # Numpy int64 menggunakan konvensi Python untuk modulo (hasil selalu >= 0 jika
    # pembagi positif), sehingga hasilnya dijamin {0, 1} tanpa np.abs().
    half_delta = delta / 2.0
    quantized_index = np.round(coeffs_flat / half_delta).astype(np.int64)
    bits_flat = (quantized_index % 2).astype(np.uint8)

    # --- Reshape ke dimensi watermark ---
    watermark_recovered = bits_flat.reshape(wm_h, wm_w).astype(np.uint8).astype(np.uint8)

    # --- Susun metadata extraction ---
    extraction_info: Dict[str, Any] = {
        "delta": float(delta),
        "watermark_shape": (wm_h, wm_w),
        "n_bits_extracted": int(n_bits_required),
        "n_coefficients_used": int(n_bits_required),
    }

    logger.debug(
        "extract_watermark_qim: delta=%.2f, watermark_shape=%s, "
        "%d bit diekstraksi.",
        delta, (wm_h, wm_w), n_bits_required,
    )

    return watermark_recovered, extraction_info
