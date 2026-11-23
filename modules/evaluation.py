"""
evaluation.py - Metrik evaluasi watermarking (Package 04, Tahap 2).

Modul ini hanya MENGHITUNG metrik. Modul ini TIDAK membaca file, TIDAK melakukan
embedding/extraction, TIDAK memberi serangan, dan TIDAK menyimpan CSV/grafik.

Empat metrik
    calculate_psnr()  - PSNR (dB)             -> imperceptibility
    calculate_ssim()  - SSIM                  -> imperceptibility
    calculate_ncc()   - NCC Pearson (zero-mean) -> robustness
    calculate_ber()   - Bit Error Rate        -> robustness

Dua pembungkus tipis (hanya memanggil empat fungsi di atas)
    evaluate_imperceptibility() - PSNR/SSIM channel pembawa dan RGB utuh
    evaluate_robustness()       - NCC, BER, dan (opsional) PSNR/SSIM pasca-serangan

PENENTUAN OBJEK PEMBANDING (dilakukan oleh PEMANGGIL, mis. experiment runner)
    Fungsi metrik bersifat generik: menghitung metrik pada pasangan array valid apa pun.
    Pasangan yang disepakati:
        PSNR_channel / SSIM_channel : channel asli      <-> channel watermarked
        PSNR_rgb     / SSIM_rgb     : host RGB asli     <-> host RGB watermarked (tambahan)
        NCC / BER                   : watermark asli    <-> watermark hasil ekstraksi
        PSNR_attack / SSIM_attack   : channel watermarked yang dibulatkan ke uint8
                                      (sumber serangan)  <-> channel terserang

CATATAN
    * data_range selalu 255 (tetap), BUKAN rentang aktual citra. Channel watermarked
      float64 dari Package 02 tidak di-clip dan dapat sedikit keluar dari 0-255.
    * PSNR_channel biasanya dihitung pada channel float64 (efek embedding murni),
      sedangkan PSNR_rgb pada RGB uint8 hasil perakitan (citra yang disimpan). Keduanya
      sengaja diberi nama kolom berbeda. PSNR_rgb pada embedding RGB tampak lebih tinggi
      (+-4-5 dB) karena MSE terbagi tiga channel; itu artefak, bukan kualitas yang lebih
      baik, sehingga PSNR_channel dipakai untuk membandingkan keenam channel.
    * BER di sini SENGAJA ketat (ukuran harus sama, nilai harus {0,1}). BER milik
      Package 03 (watermark_statistics.compute_extraction_statistics) memotong diam-diam
      array berbeda ukuran; pada input valid keduanya menghasilkan nilai yang sama.
    * Semua fungsi bekerja pada salinan; input asli tidak pernah diubah.

Dependensi: numpy, scikit-image.
"""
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

DATA_RANGE = 255.0          # rentang piksel tetap untuk PSNR dan SSIM
_SSIM_WIN_SIZE = 7          # window default scikit-image


# ===========================================================================
# Fungsi pembantu internal
# ===========================================================================

def _check_array(arr, name: str) -> np.ndarray:
    """Memastikan `arr` ndarray numerik (bukan bool/complex), tidak kosong, bukan skalar."""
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
    """
    Memvalidasi sepasang array (tipe, ukuran sama, finite) lalu mengembalikan
    dua SALINAN float64. Salinan float64 mencegah overflow uint8 saat pengurangan.
    """
    _check_array(a, name_a)
    _check_array(b, name_b)
    if a.shape != b.shape:
        raise ValueError(
            f"Ukuran {name_a} {a.shape} tidak sama dengan {name_b} {b.shape}."
        )
    a64 = a.astype(np.float64)   # astype selalu membuat salinan
    b64 = b.astype(np.float64)
    if not np.isfinite(a64).all():
        raise ValueError(f"{name_a} mengandung NaN atau Inf.")
    if not np.isfinite(b64).all():
        raise ValueError(f"{name_b} mengandung NaN atau Inf.")
    return a64, b64


def _check_data_range(data_range) -> float:
    """data_range harus bilangan real positif dan finite (bool ditolak)."""
    if isinstance(data_range, bool) or not isinstance(data_range, numbers.Real):
        raise TypeError(f"data_range harus bilangan, diterima {type(data_range).__name__}.")
    data_range = float(data_range)
    if not np.isfinite(data_range) or data_range <= 0:
        raise ValueError(f"data_range harus positif dan finite, diterima {data_range}.")
    return data_range


def _to_binary(arr, name: str) -> np.ndarray:
    """
    Memvalidasi array biner lalu mengembalikan salinan uint8 bernilai {0, 1}.

    Diterima: bool, integer, atau float yang seluruh nilainya tepat 0 atau 1
    (selaras dengan validasi Package 03). Nilai lain (termasuk NaN) -> ValueError.
    """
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
    is_binary = (arr == 0) | (arr == 1)          # NaN -> False
    if not is_binary.all():
        bad = np.unique(arr[~is_binary])
        raise ValueError(
            f"{name} hanya boleh bernilai 0 atau 1, ditemukan nilai lain: {bad.tolist()[:5]}."
        )
    return arr.astype(np.uint8)


def _is_constant(arr: np.ndarray) -> bool:
    """True bila semua elemen sama persis."""
    return bool(np.all(arr == arr.flat[0]))


# ===========================================================================
# A. PSNR
# ===========================================================================

def calculate_psnr(
    original: np.ndarray,
    watermarked: np.ndarray,
    data_range: float = DATA_RANGE,
) -> float:
    """
    Peak Signal-to-Noise Ratio antara dua citra/channel (satuan dB).

        MSE  = (1/N) * sum((I_i - W_i)^2)
        PSNR = 10 * log10(data_range^2 / MSE)

    Args:
        original   : array numerik (channel 2D atau RGB 3D), citra pembanding.
        watermarked: array numerik, ukuran sama dengan `original`.
        data_range : nilai maksimum representasi piksel; selalu 255 (jangan diambil
                     dari nilai aktual citra agar antar channel sebanding).

    Returns:
        float PSNR dalam dB; `float('inf')` bila kedua array identik (MSE = 0).

    Raises:
        TypeError : input bukan ndarray numerik / data_range bukan bilangan.
        ValueError: ukuran berbeda, kosong, mengandung NaN/Inf, atau data_range tidak valid.
    """
    data_range = _check_data_range(data_range)
    a, b = _validate_pair(original, watermarked, "original", "watermarked")
    mse = float(np.mean((a - b) ** 2))
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10((data_range ** 2) / mse))


# ===========================================================================
# B. SSIM
# ===========================================================================

def calculate_ssim(
    original: np.ndarray,
    watermarked: np.ndarray,
    data_range: float = DATA_RANGE,
) -> float:
    """
    Structural Similarity Index (rata-rata peta SSIM, scikit-image, window 7x7).

    Args:
        original   : channel 2D (H, W) atau RGB 3D (H, W, 3); kanal warna di sumbu terakhir.
        watermarked: array dengan ukuran sama dengan `original`.
        data_range : rentang piksel; selalu 255 (eksplisit, bukan rentang aktual citra).

    Returns:
        float SSIM; 1.0 untuk citra identik.

    Raises:
        TypeError : input bukan ndarray numerik / data_range bukan bilangan.
        ValueError: ukuran berbeda, ndim bukan 2 atau 3, sisi spasial < 7 piksel
                    (window SSIM tidak muat), mengandung NaN/Inf, atau data_range tidak valid.
    """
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


# ===========================================================================
# C. NCC (Pearson, zero-mean)
# ===========================================================================

def calculate_ncc(
    original_watermark: np.ndarray,
    extracted_watermark: np.ndarray,
) -> float:
    """
    Normalized Cross-Correlation zero-mean (korelasi Pearson) antara dua watermark.

        NCC = sum((W - mean(W)) * (W' - mean(W'))) /
              sqrt(sum((W - mean(W))^2) * sum((W' - mean(W'))^2))

    Zero-mean dipakai karena watermark biner tidak seimbang (proporsi bit 1 != 0,5):
    NC mentah bisa tampak tinggi (+-0,5) pada hasil ekstraksi yang sebenarnya acak,
    sedangkan NCC Pearson +-0 pada kondisi itu.

    Args:
        original_watermark : array numerik (mis. (32, 32) uint8 {0,1}).
        extracted_watermark: array numerik, ukuran sama.

    Returns:
        float dalam [-1, 1].
            1.0  -> identik (juga bila keduanya identik dan konstan);
            ~0   -> tanpa korelasi (acak);
            -1.0 -> terbalik total.
        `float('nan')` bila penyebut nol dan keduanya TIDAK identik (salah satu atau
        keduanya konstan): korelasi tidak terdefinisi, sengaja bukan 0.

    Raises:
        TypeError : input bukan ndarray numerik.
        ValueError: ukuran berbeda, kosong, atau mengandung NaN/Inf.
    """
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
    return float(np.clip(ncc, -1.0, 1.0))   # buang galat pembulatan (mis. 1.0000000002)


# ===========================================================================
# D. BER
# ===========================================================================

def calculate_ber(
    original_watermark: np.ndarray,
    extracted_watermark: np.ndarray,
) -> float:
    """
    Bit Error Rate = jumlah bit yang salah / jumlah total bit.

    Args:
        original_watermark : array biner {0,1} (bool, integer, atau float 0.0/1.0).
        extracted_watermark: array biner {0,1}, ukuran sama dengan `original_watermark`.

    Returns:
        float dalam [0, 1]: 0.0 semua bit benar; ~0,5 mendekati acak (untuk watermark
        yang bit-nya seimbang); 1.0 semua bit terbalik.

    Raises:
        TypeError : input bukan ndarray.
        ValueError: ukuran berbeda (TIDAK dipotong diam-diam), kosong, atau ada nilai
                    selain 0 dan 1.

    Catatan: tidak ada thresholding ulang; hasil ekstraksi Package 03 sudah biner.
    """
    w = _to_binary(original_watermark, "original_watermark")
    e = _to_binary(extracted_watermark, "extracted_watermark")
    if w.shape != e.shape:
        raise ValueError(
            f"Ukuran original_watermark {w.shape} tidak sama dengan "
            f"extracted_watermark {e.shape}."
        )
    return float(np.count_nonzero(w != e)) / float(w.size)


# ===========================================================================
# E. Pembungkus
# ===========================================================================

def evaluate_imperceptibility(
    original_channel: np.ndarray,
    watermarked_channel: np.ndarray,
    original_rgb: Optional[np.ndarray] = None,
    watermarked_rgb: Optional[np.ndarray] = None,
) -> Dict[str, Optional[float]]:
    """
    Imperceptibility kondisi no-attack: PSNR dan SSIM channel pembawa (evaluasi utama,
    adil antar keenam channel) dan, bila diberikan, RGB utuh (evaluasi tambahan).

    Args:
        original_channel   : channel asli 2D.
        watermarked_channel: channel watermarked 2D (float64 tanpa pembulatan diperbolehkan).
        original_rgb       : host RGB asli (H, W, 3), opsional.
        watermarked_rgb    : host RGB watermarked (H, W, 3), opsional.
                             `original_rgb` dan `watermarked_rgb` harus diberikan bersamaan.

    Returns:
        dict {"PSNR_channel", "SSIM_channel", "PSNR_rgb", "SSIM_rgb"};
        nilai RGB bernilai None bila RGB tidak diberikan.

    Raises:
        ValueError: hanya salah satu dari original_rgb / watermarked_rgb yang diberikan,
                    atau validasi metrik gagal.
    """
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
    """
    Robustness: NCC dan BER antara watermark asli dan hasil ekstraksi. Bila
    `reference_channel` dan `attacked_channel` diberikan, PSNR_attack dan SSIM_attack
    ikut dihitung (dampak serangan saja).

    Args:
        original_watermark : watermark biner asli.
        extracted_watermark: watermark biner hasil ekstraksi (tanpa atau dengan serangan).
        reference_channel  : channel sumber serangan (disarankan: watermarked yang sudah
                             dibulatkan ke uint8), opsional.
        attacked_channel   : channel setelah serangan, opsional.
                             Keduanya harus diberikan bersamaan.

    Returns:
        dict {"NCC", "BER"} ditambah {"PSNR_attack", "SSIM_attack"} hanya bila kedua
        channel diberikan. Kuncinya sengaja tidak ada (bukan None) pada kondisi no-attack.

    Raises:
        ValueError: hanya salah satu channel yang diberikan, atau validasi metrik gagal.
    """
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