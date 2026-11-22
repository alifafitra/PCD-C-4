"""
dwt_haar.py - Haar DWT Level 1 untuk watermarking hybrid DWT-DCT (Package 02).

Tanggung jawab modul:
    * Validasi input kanal citra 2D.
    * Haar DWT level-1 maju: menghasilkan sub-band LL, LH, HL, HH.
    * Haar DWT inverse: rekonstruksi kanal dari empat sub-band.
    * Statistik energi per sub-band.

Konvensi PyWavelets (pywt.dwt2):
    coeffs = pywt.dwt2(image, wavelet, mode)
    coeffs -> (LL, (LH, HL, HH))
        LL  : koefisien aproksimasi (low-low)
        LH  : detail vertikal (low-high)  — perubahan horizontal
        HL  : detail horizontal (high-low) — perubahan vertikal
        HH  : detail diagonal (high-high)

Boundary mode:
    Gunakan 'periodization' agar sub-band LL berukuran tepat N/2 × M/2
    untuk input berukuran N × M (N dan M genap).
    Ini PENTING agar 512 × 512 → LL 512 × 512 untuk host 1024 × 1024.

    Mode 'periodization' (alias 'per') adalah satu-satunya mode PyWavelets
    yang menjamin ukuran sub-band = ceil(N/2) = N/2 untuk N genap.

Dependencies:
    numpy, pywt (PyWavelets)

Kompatibilitas:
    * Menerima kanal float64 (Y, Cb, Cr dari color_conversion.py)
      maupun uint8 (R, G, B dari image_loader.py) — keduanya dikonversi ke float64.
    * Output sub-band selalu float64.
    * Tidak melakukan clipping atau konversi ke uint8.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional, Tuple

import numpy as np
import pywt

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Konstanta default
# ---------------------------------------------------------------------------
DEFAULT_WAVELET: str = "haar"
DEFAULT_LEVEL: int = 1
DEFAULT_MODE: str = "periodization"  # pastikan ukuran sub-band = N/2 × M/2

# Tipe alias
SubBands = Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]  # LL, LH, HL, HH
Coefficients = Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray]]


# ===========================================================================
# A. Validasi Input
# ===========================================================================

def validate_dwt_input(image: np.ndarray) -> None:
    """
    Memvalidasi input sebelum DWT.

    Ketentuan:
        * NumPy ndarray.
        * Matriks 2D (H, W) — satu kanal saja.
        * Tidak mengandung NaN atau nilai tak-hingga.
        * Dimensi H dan W keduanya > 0.
        * Tipe data numerik (integer atau floating point).

    Args:
        image: array yang akan divalidasi.

    Raises:
        TypeError : bukan ndarray atau tipe data non-numerik.
        ValueError: dimensi tidak valid, kosong, atau mengandung NaN/Inf.
    """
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
    # Peringatan: dimensi tidak genap → sub-band tidak tepat N/2
    if image.shape[0] % 2 != 0 or image.shape[1] % 2 != 0:
        logger.warning(
            "Dimensi input DWT (%s) tidak genap. Mode 'periodization' akan "
            "menggunakan ceiling division untuk ukuran sub-band.",
            image.shape,
        )


# ===========================================================================
# B. Haar DWT Maju
# ===========================================================================

def apply_haar_dwt(
    image: np.ndarray,
    level: int = DEFAULT_LEVEL,
    wavelet: str = DEFAULT_WAVELET,
    mode: str = DEFAULT_MODE,
) -> SubBands:
    """
    Melakukan Haar DWT level-1 pada kanal citra 2D.

    Proses matematis (level 1):
        1. Konvolusi baris dengan filter Low (L) dan High (H) → downsample 2.
        2. Konvolusi kolom dengan L dan H → downsample 2.
        3. Menghasilkan empat sub-band:
           LL (LL-pass): informasi aproksimasi rendah.
           LH (LH-pass): detail vertikal — tepi horizontal.
           HL (HL-pass): detail horizontal — tepi vertikal.
           HH (HH-pass): detail diagonal — tepi diagonal.

    Filter Haar:
        Low  (L): [1/√2, 1/√2]   — rata-rata lokal
        High (H): [1/√2, -1/√2]  — selisih lokal

    Args:
        image  : kanal 2D (H, W), uint8 atau float; dikonversi ke float64.
        level  : level DWT (default 1).
        wavelet: nama wavelet PyWavelets (default 'haar').
        mode   : boundary extension mode (default 'periodization').

    Returns:
        (LL, LH, HL, HH), masing-masing ndarray float64.
        Untuk input 1024 × 1024 dengan mode 'periodization':
            LL → (512, 512), LH → (512, 512), HL → (512, 512), HH → (512, 512).

    Raises:
        TypeError / ValueError: lihat validate_dwt_input.
        ValueError: level < 1.
    """
    validate_dwt_input(image)
    if level < 1:
        raise ValueError(f"Level DWT harus >= 1, diterima {level}.")

    img_f64 = image.astype(np.float64)

    # pywt.wavedec2 untuk level arbitrer; level=1 identik dengan dwt2
    coeffs = pywt.wavedec2(img_f64, wavelet=wavelet, mode=mode, level=level)
    # coeffs[0]        : LL (level teratas)
    # coeffs[1]        : (LH, HL, HH) level terluar  — untuk level=1 ini adalah satu-satunya detail
    # coeffs[2..level] : detail level lebih dalam (hanya ada jika level > 1)
    #
    # Untuk level=1:
    #   coeffs = [LL, (LH, HL, HH)]
    # Untuk level=2:
    #   coeffs = [LL2, (LH2, HL2, HH2), (LH1, HL1, HH1)]
    # Package 02 menggunakan level=1 sebagai default.

    ll = coeffs[0]
    lh, hl, hh = coeffs[1]  # (LH, HL, HH) dari level pertama

    logger.debug(
        "Haar DWT level=%d selesai. Shapes: LL=%s LH=%s HL=%s HH=%s",
        level, ll.shape, lh.shape, hl.shape, hh.shape,
    )
    return ll, lh, hl, hh


# ===========================================================================
# C. Haar DWT Inverse
# ===========================================================================

def inverse_haar_dwt(
    coefficients: SubBands,
    original_shape: Optional[Tuple[int, int]] = None,
    wavelet: str = DEFAULT_WAVELET,
    mode: str = DEFAULT_MODE,
) -> np.ndarray:
    """
    Melakukan inverse Haar DWT untuk merekonstruksi kanal dari sub-band.

    Args:
        coefficients   : tuple (LL, LH, HL, HH), masing-masing ndarray float64.
        original_shape : (H, W) kanal asli. Jika diberikan, output di-trim/pad
                         agar dimensinya persis sama (menangani efek periodization).
        wavelet        : nama wavelet (default 'haar').
        mode           : boundary extension mode (default 'periodization').

    Returns:
        Kanal hasil rekonstruksi, ndarray float64, shape (H, W).
        TIDAK dilakukan clipping atau konversi ke uint8.

    Raises:
        TypeError : coefficients bukan tuple/list 4 ndarray.
        ValueError: salah satu sub-band bukan 2D ndarray float.
    """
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

    # Konversi ke float64 jika belum
    ll_f = ll.astype(np.float64)
    lh_f = lh.astype(np.float64)
    hl_f = hl.astype(np.float64)
    hh_f = hh.astype(np.float64)

    # Rekonstruksi dengan pywt.waverec2
    # Format input waverec2: [LL, (LH, HL, HH)]
    coeffs_pywt = [ll_f, (lh_f, hl_f, hh_f)]
    reconstructed = pywt.waverec2(coeffs_pywt, wavelet=wavelet, mode=mode)

    # Sesuaikan dimensi dengan original_shape (efek periodization bisa menambah 1 piksel)
    if original_shape is not None:
        h, w = original_shape
        # Trim jika lebih besar, pad nol jika lebih kecil (tidak seharusnya terjadi)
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


# ===========================================================================
# D. Statistik Energi Sub-band
# ===========================================================================

def calculate_subband_energy(coefficients: SubBands) -> Dict[str, float]:
    """
    Menghitung energi setiap sub-band DWT.

    Definisi energi (L2-norm squared):
        E(X) = Σ x_i²   untuk semua elemen x_i dalam sub-band X.

    Args:
        coefficients: tuple (LL, LH, HL, HH), masing-masing ndarray float64.

    Returns:
        dict berisi:
            'energy_LL'      : energi sub-band LL (float).
            'energy_LH'      : energi sub-band LH (float).
            'energy_HL'      : energi sub-band HL (float).
            'energy_HH'      : energi sub-band HH (float).
            'energy_total'   : jumlah energi semua sub-band (float).
            'percent_LL'     : persentase energi LL terhadap total (float).
            'percent_LH'     : persentase energi LH terhadap total (float).
            'percent_HL'     : persentase energi HL terhadap total (float).
            'percent_HH'     : persentase energi HH terhadap total (float).

    Raises:
        TypeError / ValueError: lihat inverse_haar_dwt untuk validasi sub-band.
    """
    if not (isinstance(coefficients, (tuple, list)) and len(coefficients) == 4):
        raise TypeError("coefficients harus tuple/list 4 elemen (LL, LH, HL, HH).")

    ll, lh, hl, hh = coefficients

    def _energy(arr: np.ndarray) -> float:
        """E = Σ x_i²"""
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
