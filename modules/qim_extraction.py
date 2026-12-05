"""Ekstraksi blind watermark biner dari koefisien DCT menggunakan Quantization Index Modulation (QIM)."""

from __future__ import annotations

import logging
from typing import Any, Dict, Tuple

import numpy as np

try:
    import config as _config
    DEFAULT_DELTA: float = float(_config.QIM_DELTA)
except (ImportError, AttributeError):
    DEFAULT_DELTA: float = 30.0

logger = logging.getLogger(__name__)

_MIN_DELTA: float = 1e-6


# Validasi
def _validate_extracted_coefficients(
    coefficients: np.ndarray,
    name: str = "extracted_coefficients",
) -> None:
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


# Extraction
def extract_watermark_qim(
    extracted_coefficients: np.ndarray,
    watermark_shape: Tuple[int, int],
    delta: float = DEFAULT_DELTA,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Mengekstraksi watermark biner {0, 1} secara blind dari koefisien DCT menggunakan QIM."""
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

    coeffs = extracted_coefficients.astype(np.float64)

    if extracted_coefficients.shape == (wm_h, wm_w):
        coeffs_flat = coeffs.ravel()
    else:
        logger.info(
            "extract_watermark_qim: shape koefisien %s tidak cocok dengan "
            "watermark_shape (%d, %d). Mengambil %d koefisien pertama.",
            extracted_coefficients.shape, wm_h, wm_w, n_bits_required,
        )
        coeffs_flat = coeffs.ravel()[:n_bits_required]

    # b_hat = round(y / (Δ/2)) mod 2; int64 modulo selalu non-negatif untuk pembagi positif
    half_delta = delta / 2.0
    quantized_index = np.round(coeffs_flat / half_delta).astype(np.int64)
    bits_flat = (quantized_index % 2).astype(np.uint8)

    watermark_recovered = bits_flat.reshape(wm_h, wm_w).astype(np.uint8).astype(np.uint8)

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
