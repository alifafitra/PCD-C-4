"""
attack_simulation.py - Simulasi serangan pada citra watermarked (Package 04, Tahap 1).

Tugas modul ini hanya satu: menerima SATU channel watermarked, memberi serangan,
lalu mengembalikan channel yang sudah diserang. Modul ini TIDAK menghitung metrik
(PSNR/SSIM/NCC/BER) dan TIDAK melakukan embedding/extraction; itu tanggung jawab
modul lain.

Empat serangan yang disepakati kelompok:
    gaussian_noise()    - menambah noise Gaussian
    salt_and_pepper()   - mengganti sebagian piksel menjadi putih/hitam
    jpeg_compression()  - kompresi JPEG (lossy) lalu dibaca kembali
    median_filtering()  - filter median

KONTRAK INPUT/OUTPUT (disesuaikan dengan Package 01-03)
    Input  : channel 2D (H, W), dtype uint8 ATAU float (misalnya channel float64
             hasil reconstruct_from_embedding_coefficients()). Citra RGB (H, W, 3)
             ditolak karena seluruh pipeline Package 02-03 memproses satu channel
             2D per eksperimen.
    Output : channel 2D uint8, shape SAMA dengan input, nilai 0-255. Hasilnya bisa
             langsung diberikan ke extract_dct_coefficients() (Package 02).

    Mengapa uint8? Pillow (JPEG) dan OpenCV (median) bekerja pada uint8. Channel
    float64 dari Package 02 tidak di-clip (bisa sedikit di luar 0-255), sehingga
    setiap fungsi di sini lebih dulu membulatkan dan meng-clip ke 0-255. Langkah itu
    SAMA untuk keempat serangan, jadi perbandingan antar serangan tetap adil.

    Input asli tidak pernah diubah (semua fungsi bekerja pada salinan).

Reproducibility: serangan acak (Gaussian, Salt & Pepper) menerima parameter `seed`.
Seed yang sama menghasilkan hasil yang sama.

Dependensi: numpy, opencv-python (median), Pillow (JPEG).
"""
from __future__ import annotations

import io
import numbers
from typing import Optional

import cv2
import numpy as np
from PIL import Image

__all__ = [
    "gaussian_noise",
    "salt_and_pepper",
    "jpeg_compression",
    "median_filtering",
]

_PIXEL_MAX = 255.0


# ===========================================================================
# Fungsi pembantu internal (validasi)
# ===========================================================================

def _prepare_channel(image: np.ndarray) -> np.ndarray:
    """
    Memvalidasi channel lalu mengubahnya menjadi salinan uint8 2D (0-255).

    Aturan:
        * harus np.ndarray 2D dan tidak kosong;
        * dtype uint8 -> disalin apa adanya;
        * dtype float -> harus finite (tanpa NaN/Inf), lalu dibulatkan ke integer
          terdekat dan di-clip ke 0-255;
        * dtype lain (int, bool, dll.) ditolak agar tidak terjadi konversi diam-diam.

    Returns:
        Salinan baru (C-contiguous) bertipe uint8, shape sama dengan input.

    Raises:
        TypeError : input bukan np.ndarray atau dtype tidak didukung.
        ValueError: ndim bukan 2, array kosong, atau float mengandung NaN/Inf.
    """
    if not isinstance(image, np.ndarray):
        raise TypeError(f"image harus np.ndarray, diterima {type(image).__name__}")
    if image.ndim != 2:
        raise ValueError(
            "image harus channel 2D (H, W); diterima ndim="
            f"{image.ndim}, shape={image.shape}. Pisahkan channel terlebih dahulu "
            "(pipeline Package 02-03 memproses satu channel per eksperimen)."
        )
    if image.size == 0:
        raise ValueError("image tidak boleh kosong")

    if image.dtype == np.uint8:
        return np.ascontiguousarray(image.copy())
    if np.issubdtype(image.dtype, np.floating):
        if not np.all(np.isfinite(image)):
            raise ValueError("image float mengandung NaN atau Inf")
        rounded = np.clip(np.rint(image), 0.0, _PIXEL_MAX)
        return np.ascontiguousarray(rounded.astype(np.uint8))
    raise TypeError(
        f"dtype {image.dtype} tidak didukung; gunakan uint8 atau float (mis. float64)"
    )


def _check_number(value, name: str) -> float:
    """Memastikan `value` bilangan real yang finite (bool ditolak). Mengembalikan float."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} harus bilangan, diterima {type(value).__name__}")
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{name} harus finite, diterima {value}")
    return value


def _check_int(value, name: str) -> int:
    """Memastikan `value` bilangan bulat (bool ditolak). Mengembalikan int."""
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} harus bilangan bulat, diterima {type(value).__name__}")
    return int(value)


def _make_rng(seed: Optional[int]) -> np.random.Generator:
    """Membuat generator acak dari seed (None = acak tak terulang)."""
    if seed is not None:
        seed = _check_int(seed, "seed")
        if seed < 0:
            raise ValueError(f"seed tidak boleh negatif, diterima {seed}")
    return np.random.default_rng(seed)


# ===========================================================================
# A. Gaussian Noise
# ===========================================================================

def gaussian_noise(
    image: np.ndarray,
    variance: float = 0.001,
    mean: float = 0.0,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Menambahkan noise Gaussian ke setiap piksel.

    SKALA PARAMETER (penting): `variance` dan `mean` dinyatakan pada skala piksel
    [0, 1], sama seperti konvensi umum (mis. skimage.util.random_noise). Karena data
    kita berskala 0-255, fungsi ini mengonversinya:

        sigma_255 = sqrt(variance) * 255      (NumPy butuh standar deviasi, BUKAN varians)
        mean_255  = mean * 255

    Contoh: variance 0.001 -> sigma ~ 8.06; 0.005 -> 18.0; 0.01 -> 25.5; 0.02 -> 36.1.

    Hasil dibulatkan dan di-clip ke 0-255 (clip membuat rata-rata noise sedikit
    menyimpang pada piksel yang sudah hitam/putih; ini perilaku wajar citra uint8).

    Args:
        image   : channel 2D uint8 atau float (lihat kontrak di docstring modul).
        variance: varians noise pada skala [0, 1]; harus > 0. Default 0.001.
        mean    : rata-rata noise pada skala [0, 1]. Default 0.0.
        seed    : seed acak (int >= 0) atau None.

    Returns:
        Channel 2D uint8, shape sama dengan input.

    Raises:
        TypeError/ValueError: input atau parameter tidak valid.
    """
    arr = _prepare_channel(image)
    variance = _check_number(variance, "variance")
    mean = _check_number(mean, "mean")
    if variance <= 0:
        raise ValueError(f"variance harus > 0, diterima {variance}")
    rng = _make_rng(seed)

    sigma_255 = np.sqrt(variance) * _PIXEL_MAX
    noise = rng.normal(loc=mean * _PIXEL_MAX, scale=sigma_255, size=arr.shape)
    noisy = arr.astype(np.float64) + noise
    return np.clip(np.rint(noisy), 0.0, _PIXEL_MAX).astype(np.uint8)


# ===========================================================================
# B. Salt and Pepper Noise
# ===========================================================================

def salt_and_pepper(
    image: np.ndarray,
    amount: float = 0.01,
    salt_vs_pepper: float = 0.5,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Mengganti sebagian piksel menjadi putih (salt, 255) atau hitam (pepper, 0).

    Jumlah piksel yang terkena dipilih TEPAT: n = round(amount * jumlah_piksel),
    dipilih acak tanpa pengulangan. Dari n piksel itu, round(n * salt_vs_pepper)
    menjadi 255 dan sisanya menjadi 0. Dengan cara ini proporsi serangan konsisten
    antar run dan antar channel.

    Args:
        image         : channel 2D uint8 atau float.
        amount        : proporsi piksel yang terkena noise, 0 < amount <= 1. Default 0.01.
        salt_vs_pepper: proporsi salt dari seluruh piksel ber-noise, 0..1
                        (0.5 = jumlah putih dan hitam sama). Default 0.5.
        seed          : seed acak (int >= 0) atau None.

    Returns:
        Channel 2D uint8, shape sama dengan input.

    Raises:
        TypeError/ValueError: input atau parameter tidak valid, atau `amount` terlalu
        kecil sehingga tidak ada piksel yang terkena.
    """
    arr = _prepare_channel(image)
    amount = _check_number(amount, "amount")
    salt_vs_pepper = _check_number(salt_vs_pepper, "salt_vs_pepper")
    if not 0.0 < amount <= 1.0:
        raise ValueError(f"amount harus pada (0, 1], diterima {amount}")
    if not 0.0 <= salt_vs_pepper <= 1.0:
        raise ValueError(f"salt_vs_pepper harus pada [0, 1], diterima {salt_vs_pepper}")
    rng = _make_rng(seed)

    n_noisy = int(round(amount * arr.size))
    if n_noisy < 1:
        raise ValueError(
            f"amount={amount} terlalu kecil untuk citra {arr.shape}: tidak ada piksel yang terkena"
        )
    n_salt = int(round(n_noisy * salt_vs_pepper))

    chosen = rng.choice(arr.size, size=n_noisy, replace=False)
    flat = arr.reshape(-1)             # view dari salinan `arr`; input asli aman
    flat[chosen[:n_salt]] = 255
    flat[chosen[n_salt:]] = 0
    return arr


# ===========================================================================
# C. JPEG Compression
# ===========================================================================

def jpeg_compression(image: np.ndarray, quality: int = 70) -> np.ndarray:
    """
    Mengompresi channel dengan JPEG (lossy) lalu membacanya kembali.

    Channel diperlakukan sebagai citra grayscale (mode "L" di Pillow): tidak ada
    konversi warna maupun chroma subsampling, jadi efeknya terbatas pada kompresi
    blok 8x8 itu sendiri. Proses dilakukan di memori (io.BytesIO), tanpa file
    sementara. Fungsi ini deterministik (tidak butuh seed).

    Args:
        image  : channel 2D uint8 atau float.
        quality: kualitas JPEG, bilangan bulat 1-100 (100 = terbaik). Default 70.

    Returns:
        Channel 2D uint8, shape sama dengan input.

    Raises:
        TypeError/ValueError: input atau parameter tidak valid.
        RuntimeError: hasil dekode JPEG berbeda ukuran dari input (tidak diharapkan).
    """
    arr = _prepare_channel(image)
    quality = _check_int(quality, "quality")
    if not 1 <= quality <= 100:
        raise ValueError(f"quality harus 1-100, diterima {quality}")

    buffer = io.BytesIO()
    Image.fromarray(arr).save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    with Image.open(buffer) as decoded:
        result = np.array(decoded)

    if result.shape != arr.shape or result.dtype != np.uint8:
        raise RuntimeError(
            f"Hasil JPEG tidak sesuai: shape {result.shape}/{result.dtype}, "
            f"diharapkan {arr.shape}/uint8"
        )
    return result


# ===========================================================================
# D. Median Filtering
# ===========================================================================

def median_filtering(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """
    Menerapkan filter median kernel_size x kernel_size (OpenCV).

    Tiap piksel diganti median nilai piksel di sekitarnya. Dimensi citra tidak
    berubah (tepi ditangani OpenCV dengan memperluas piksel tepi). Deterministik.

    Args:
        image      : channel 2D uint8 atau float.
        kernel_size: ukuran kernel; bilangan bulat ganjil >= 3 dan tidak melebihi
                     sisi terpendek citra. Default 3.

    Returns:
        Channel 2D uint8, shape sama dengan input.

    Raises:
        TypeError/ValueError: input atau parameter tidak valid.
    """
    arr = _prepare_channel(image)
    kernel_size = _check_int(kernel_size, "kernel_size")
    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError(f"kernel_size harus ganjil dan >= 3, diterima {kernel_size}")
    if kernel_size > min(arr.shape):
        raise ValueError(
            f"kernel_size ({kernel_size}) melebihi sisi terpendek citra {min(arr.shape)}"
        )
    return cv2.medianBlur(arr, kernel_size)