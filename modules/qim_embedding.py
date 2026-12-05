"""Embedding watermark biner pada koefisien DCT menggunakan Quantization Index Modulation (QIM)."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import numpy as np

try:
    import config as _config
    DEFAULT_DELTA: float = float(_config.QIM_DELTA)
except (ImportError, AttributeError):
    DEFAULT_DELTA: float = 30.0

logger = logging.getLogger(__name__)

_MIN_DELTA: float = 1e-6


# Validasi
def _validate_coefficients(
    coefficients: np.ndarray,
    name: str = "coefficients",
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
    if not np.issubdtype(coefficients.dtype, np.floating):
        pass
    if np.issubdtype(coefficients.dtype, np.floating) and not np.isfinite(coefficients).all():
        raise ValueError(f"{name} mengandung NaN atau Inf.")


def _validate_watermark_binary(watermark: np.ndarray) -> None:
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


# Embedding
def embed_watermark_qim(
    selected_coefficients: np.ndarray,
    watermark_binary: np.ndarray,
    delta: float = DEFAULT_DELTA,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Menyisipkan bit watermark biner {0, 1} ke koefisien DCT menggunakan uniform scalar QIM."""
    _validate_coefficients(selected_coefficients, "selected_coefficients")
    _validate_watermark_binary(watermark_binary)
    _validate_delta(delta)

    if selected_coefficients.shape != watermark_binary.shape:
        raise ValueError(
            f"Dimensi selected_coefficients {selected_coefficients.shape} "
            f"tidak cocok dengan watermark_binary {watermark_binary.shape}. "
            f"Pastikan watermark sudah diproses ke ukuran yang sesuai dengan "
            f"kapasitas koefisien yang tersedia."
        )

    n_capacity = selected_coefficients.size
    n_bits = watermark_binary.size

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

    coeffs = selected_coefficients.astype(np.float64)
    wm_bits = watermark_binary.astype(np.float64)

    original_coefficients = coeffs.copy()

    # Dither modulation QIM: x_hat = Δ * floor(x/Δ + 0.5 - b/2) + b * Δ/2
    modified_coefficients = delta * np.floor(
        coeffs / delta + 0.5 - wm_bits / 2.0
    ) + wm_bits * (delta / 2.0)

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


# Utilitas
def to_binary_watermark(
    watermark: np.ndarray,
    threshold: Optional[float] = None,
    white_is_one: bool = True,
) -> np.ndarray:
    """Fallback konversi grayscale ke biner {0, 1} uint8 dengan threshold manual atau nilai tengah."""
    if not isinstance(watermark, np.ndarray) or watermark.ndim != 2:
        raise ValueError(
            f"watermark harus ndarray 2D, diterima shape "
            f"{getattr(watermark, 'shape', '?')}."
        )
    if watermark.size == 0:
        raise ValueError("watermark tidak boleh kosong.")

    wm_float = watermark.astype(np.float64)

    if threshold is None:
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
