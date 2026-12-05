"""Haar DWT level-1 (forward, inverse, dan statistik energi sub-band)."""

from __future__ import annotations

import logging
from typing import Dict, Optional, Tuple

import numpy as np
import pywt

logger = logging.getLogger(__name__)

# Konfigurasi Default
DEFAULT_WAVELET: str = "haar"
DEFAULT_LEVEL: int = 1
DEFAULT_MODE: str = "periodization"  # Menjamin ukuran sub-band = N/2 × M/2 untuk N, M genap

SubBands = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
Coefficients = Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray]]


# Validasi
def validate_dwt_input(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray):
        raise TypeError(
            f"Input DWT harus np.ndarray, diterima {type(image).__name__}."
        )
    if image.ndim != 2:
        raise ValueError(
            f"Input DWT harus matriks 2D (H, W), diterima shape {image.shape} "
            f"({image.ndim}D)."
        )
    if image.size == 0:
        raise ValueError("Input DWT tidak boleh kosong (size = 0).")
    if image.shape[0] < 1 or image.shape[1] < 1:
        raise ValueError(
            f"Dimensi input DWT tidak valid: {image.shape}."
        )
    if image.dtype.kind not in ("u", "i", "f"):
        raise TypeError(
            f"Tipe data input DWT harus numerik (uint/int/float), "
            f"diterima {image.dtype}."
        )
    if image.dtype.kind == "f" and not np.isfinite(image).all():
        raise ValueError(
            "Input DWT mengandung NaN atau nilai tak-hingga (Inf)."
        )
    if image.shape[0] % 2 != 0 or image.shape[1] % 2 != 0:
        logger.warning(
            "Dimensi input DWT (%s) tidak genap. Mode 'periodization' akan "
            "menggunakan ceiling division untuk ukuran sub-band.",
            image.shape,
        )


# Haar DWT Maju
def apply_haar_dwt(
    image: np.ndarray,
    level: int = DEFAULT_LEVEL,
    wavelet: str = DEFAULT_WAVELET,
    mode: str = DEFAULT_MODE,
) -> SubBands:
    """Melakukan Haar DWT maju dan mengembalikan tuple (LL, LH, HL, HH) dalam float64."""
    validate_dwt_input(image)
    if level < 1:
        raise ValueError(f"Level DWT harus >= 1, diterima {level}.")

    img_f64 = image.astype(np.float64)

    coeffs = pywt.wavedec2(img_f64, wavelet=wavelet, mode=mode, level=level)

    ll = coeffs[0]
    lh, hl, hh = coeffs[1]

    logger.debug(
        "Haar DWT level=%d selesai. Shapes: LL=%s LH=%s HL=%s HH=%s",
        level, ll.shape, lh.shape, hl.shape, hh.shape,
    )
    return ll, lh, hl, hh


# Haar DWT Inverse
def inverse_haar_dwt(
    coefficients: SubBands,
    original_shape: Optional[Tuple[int, int]] = None,
    wavelet: str = DEFAULT_WAVELET,
    mode: str = DEFAULT_MODE,
) -> np.ndarray:
    """Merekonstruksi kanal 2D float64 dari sub-band (LL, LH, HL, HH)."""
    if not (isinstance(coefficients, (tuple, list)) and len(coefficients) == 4):
        raise TypeError(
            "coefficients harus tuple/list 4 elemen (LL, LH, HL, HH)."
        )
    ll, lh, hl, hh = coefficients
    for name, arr in zip(("LL", "LH", "HL", "HH"), (ll, lh, hl, hh)):
        if not isinstance(arr, np.ndarray) or arr.ndim != 2:
            raise ValueError(
                f"Sub-band {name} harus ndarray 2D, diterima shape {getattr(arr, 'shape', '?')}."
            )

    ll_f = ll.astype(np.float64)
    lh_f = lh.astype(np.float64)
    hl_f = hl.astype(np.float64)
    hh_f = hh.astype(np.float64)

    coeffs_pywt = [ll_f, (lh_f, hl_f, hh_f)]
    reconstructed = pywt.waverec2(coeffs_pywt, wavelet=wavelet, mode=mode)

    # Sesuaikan dimensi apabila mode periodization menambah padding 1 piksel
    if original_shape is not None:
        h, w = original_shape
        rh, rw = reconstructed.shape
        if rh > h:
            reconstructed = reconstructed[:h, :]
        elif rh < h:
            reconstructed = np.pad(reconstructed, ((0, h - rh), (0, 0)))
        if rw > w:
            reconstructed = reconstructed[:, :w]
        elif rw < w:
            reconstructed = np.pad(reconstructed, ((0, 0), (0, w - rw)))

    logger.debug("Inverse Haar DWT selesai. Output shape: %s", reconstructed.shape)
    return reconstructed.astype(np.float64)


# Statistik Energi Sub-band
def calculate_subband_energy(coefficients: SubBands) -> Dict[str, float]:
    """Menghitung energi L2-norm squared (E = sum(x^2)) dan persentase tiap sub-band."""
    if not (isinstance(coefficients, (tuple, list)) and len(coefficients) == 4):
        raise TypeError("coefficients harus tuple/list 4 elemen (LL, LH, HL, HH).")

    ll, lh, hl, hh = coefficients

    def _energy(arr: np.ndarray) -> float:
        return float(np.sum(arr.astype(np.float64) ** 2))

    e_ll = _energy(ll)
    e_lh = _energy(lh)
    e_hl = _energy(hl)
    e_hh = _energy(hh)
    e_total = e_ll + e_lh + e_hl + e_hh

    if e_total == 0.0:
        p_ll = p_lh = p_hl = p_hh = 0.0
    else:
        p_ll = 100.0 * e_ll / e_total
        p_lh = 100.0 * e_lh / e_total
        p_hl = 100.0 * e_hl / e_total
        p_hh = 100.0 * e_hh / e_total

    return {
        "energy_LL": e_ll,
        "energy_LH": e_lh,
        "energy_HL": e_hl,
        "energy_HH": e_hh,
        "energy_total": e_total,
        "percent_LL": p_ll,
        "percent_LH": p_lh,
        "percent_HL": p_hl,
        "percent_HH": p_hh,
    }
