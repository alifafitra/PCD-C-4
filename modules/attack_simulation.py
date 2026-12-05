"""Simulasi serangan pada channel citra watermarked 2D (Gaussian Noise, Salt & Pepper, JPEG, Median Filtering)."""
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


# Validasi
def _prepare_channel(image: np.ndarray) -> np.ndarray:
    """Memvalidasi channel 2D dan mengonversinya menjadi salinan uint8 [0, 255]."""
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
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f"{name} harus bilangan, diterima {type(value).__name__}")
    value = float(value)
    if not np.isfinite(value):
        raise ValueError(f"{name} harus finite, diterima {value}")
    return value


def _check_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} harus bilangan bulat, diterima {type(value).__name__}")
    return int(value)


def _make_rng(seed: Optional[int]) -> np.random.Generator:
    if seed is not None:
        seed = _check_int(seed, "seed")
        if seed < 0:
            raise ValueError(f"seed tidak boleh negatif, diterima {seed}")
    return np.random.default_rng(seed)


# Gaussian Noise
def gaussian_noise(
    image: np.ndarray,
    variance: float = 0.001,
    mean: float = 0.0,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Menambahkan noise Gaussian dengan `variance` dan `mean` pada skala intensitas [0, 1]."""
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


# Salt and Pepper Noise
def salt_and_pepper(
    image: np.ndarray,
    amount: float = 0.01,
    salt_vs_pepper: float = 0.5,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Mengganti proporsi `amount` piksel acak menjadi nilai 255 (salt) atau 0 (pepper)."""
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
    flat = arr.reshape(-1)
    flat[chosen[:n_salt]] = 255
    flat[chosen[n_salt:]] = 0
    return arr


# JPEG Compression
def jpeg_compression(image: np.ndarray, quality: int = 70) -> np.ndarray:
    """Mengompresi channel 2D dengan JPEG lossy di memori tanpa konversi warna."""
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


# Median Filtering
def median_filtering(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Menerapkan filter median kernel_size x kernel_size pada channel 2D."""
    arr = _prepare_channel(image)
    kernel_size = _check_int(kernel_size, "kernel_size")
    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError(f"kernel_size harus ganjil dan >= 3, diterima {kernel_size}")
    if kernel_size > min(arr.shape):
        raise ValueError(
            f"kernel_size ({kernel_size}) melebihi sisi terpendek citra {min(arr.shape)}"
        )
    return cv2.medianBlur(arr, kernel_size)