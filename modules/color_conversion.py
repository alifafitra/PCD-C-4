"""
color_conversion.py - Ruang warna RGB dan YCbCr + pemisahan 6 channel (Anggota 1).

METODE KONVERSI : ITU-R BT.601, full-range (varian JPEG/JFIF), diimplementasikan
                  langsung dengan NumPy - TIDAK memakai cv2.cvtColor, karena
                  OpenCV menghasilkan urutan Y, Cr, Cb (YCrCb) dan membulatkan ke uint8.

    Y  =        0.299    R + 0.587    G + 0.114    B
    Cb = 128 -  0.168736 R - 0.331264 G + 0.5      B
    Cr = 128 +  0.5      R - 0.418688 G - 0.081312 B

    Inversnya dihitung dari invers matriks maju (np.linalg.inv), sehingga
    round-trip RGB -> YCbCr -> RGB akurat hingga ~1e-12 pada float64.

TIPE DATA & RENTANG
    RGB   : uint8 (atau float) dengan rentang [0, 255]; urutan channel R, G, B.
    YCbCr : float64, TIDAK dibulatkan / di-clip. Y in [0, 255]; Cb, Cr in [0.5, 255.5]
            (batas 255.5 dan 0.5 adalah sifat matematis rumus full-range ini).
    Urutan channel YCbCr di seluruh proyek: indeks 0 = Y, 1 = Cb, 2 = Cr.

Hasil embedding dapat keluar dari rentang; karena itu ycbcr_to_rgb() tidak
meng-clip secara default. Gunakan ycbcr_to_rgb_uint8() untuk hasil akhir citra.
"""
from collections import OrderedDict
from typing import Dict, Tuple

import numpy as np

import config

_FORWARD = np.array(
    [[0.299, 0.587, 0.114],
     [-0.168736, -0.331264, 0.5],
     [0.5, -0.418688, -0.081312]],
    dtype=np.float64,
)
_OFFSET = np.array([0.0, 128.0, 128.0], dtype=np.float64)
_INVERSE = np.linalg.inv(_FORWARD)


# ------------------------------------------------------------------ validasi
def _check_color_image(img: np.ndarray, name: str) -> None:
    if not isinstance(img, np.ndarray):
        raise TypeError(f"{name} harus np.ndarray, bukan {type(img).__name__}")
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError(f"{name} harus berbentuk (H, W, 3), diterima {img.shape}")
    if img.dtype.kind not in "uif":
        raise ValueError(f"{name} harus bertipe numerik (uint/int/float), diterima {img.dtype}")
    if img.shape[0] < 1 or img.shape[1] < 1:
        raise ValueError(f"Dimensi {name} tidak valid: {img.shape}")
    if img.dtype.kind == "f" and not np.isfinite(img).all():
        raise ValueError(f"{name} mengandung NaN/Inf")


def _check_plane(arr: np.ndarray, name: str) -> None:
    if not isinstance(arr, np.ndarray) or arr.ndim != 2:
        raise ValueError(f"Channel {name} harus np.ndarray 2D (H, W)")


# ------------------------------------------------------------------ konversi
def rgb_to_ycbcr(rgb: np.ndarray) -> np.ndarray:
    """
    RGB (H, W, 3) [0..255] -> YCbCr (H, W, 3) float64, urutan (Y, Cb, Cr). Tanpa pembulatan.

    Raises:
        ValueError/TypeError: input bukan (H, W, 3) numerik, mengandung NaN, atau di luar [0, 255].
    """
    _check_color_image(rgb, "RGB")
    if rgb.min() < 0 or rgb.max() > 255:
        raise ValueError(f"Nilai RGB harus dalam [0, 255], diterima [{rgb.min()}, {rgb.max()}]")
    return rgb.astype(np.float64) @ _FORWARD.T + _OFFSET


def ycbcr_to_rgb(ycbcr: np.ndarray, clip: bool = False) -> np.ndarray:
    """
    YCbCr (H, W, 3) urutan (Y, Cb, Cr) -> RGB float64 (H, W, 3), TANPA pembulatan.

    Args:
        clip: True -> nilai di-clip ke [0, 255] (masih float64).
    """
    _check_color_image(ycbcr, "YCbCr")
    rgb = (ycbcr.astype(np.float64) - _OFFSET) @ _INVERSE.T
    return np.clip(rgb, 0.0, 255.0) if clip else rgb


def ycbcr_to_rgb_uint8(ycbcr: np.ndarray) -> np.ndarray:
    """YCbCr -> RGB uint8 (clip ke [0, 255] lalu dibulatkan ke integer terdekat)."""
    return np.rint(ycbcr_to_rgb(ycbcr, clip=True)).astype(np.uint8)


# ----------------------------------------------------------------- pemisahan
def split_rgb(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """RGB (H, W, 3) -> (R, G, B), masing-masing (H, W), dtype sama dengan input (salinan)."""
    _check_color_image(rgb, "RGB")
    return tuple(np.ascontiguousarray(rgb[:, :, i]) for i in range(3))


def split_ycbcr(ycbcr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """YCbCr (H, W, 3) -> (Y, Cb, Cr), masing-masing (H, W), dtype sama dengan input (salinan)."""
    _check_color_image(ycbcr, "YCbCr")
    return tuple(np.ascontiguousarray(ycbcr[:, :, i]) for i in range(3))


# --------------------------------------------------------------- penggabungan
def _merge(a: np.ndarray, b: np.ndarray, c: np.ndarray, names: str) -> np.ndarray:
    for arr, n in zip((a, b, c), names):
        _check_plane(arr, n)
    if not (a.shape == b.shape == c.shape):
        raise ValueError(f"Shape channel {names} harus sama: {a.shape}, {b.shape}, {c.shape}")
    if not (a.dtype == b.dtype == c.dtype):
        raise ValueError(f"dtype channel {names} harus sama: {a.dtype}, {b.dtype}, {c.dtype}")
    return np.stack((a, b, c), axis=-1)


def merge_rgb(r: np.ndarray, g: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(R, G, B) masing-masing (H, W) -> RGB (H, W, 3). Urutan channel: R, G, B."""
    return _merge(r, g, b, "RGB")


def merge_ycbcr(y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    """(Y, Cb, Cr) masing-masing (H, W) -> YCbCr (H, W, 3). Urutan channel: Y, Cb, Cr."""
    return _merge(y, cb, cr, "YCbCr")


# --------------------------------------------------------------- enam channel
def get_six_channels(rgb: np.ndarray) -> "OrderedDict[str, np.ndarray]":
    """
    Dari host RGB uint8 menghasilkan enam channel (salinan independen):

        "R","G","B"  -> (H, W) dtype sama dengan input (uint8)
        "Y","Cb","Cr" -> (H, W) float64 (tidak dibulatkan)
    """
    ycbcr = rgb_to_ycbcr(rgb)
    r, g, b = split_rgb(rgb)
    y, cb, cr = split_ycbcr(ycbcr)
    channels = OrderedDict()
    for key, arr in zip(config.ALL_CHANNELS, (r, g, b, y, cb, cr)):
        channels[key] = arr
    return channels


def get_color_package(rgb: np.ndarray) -> Dict:
    """
    Paket lengkap untuk Anggota 2:
        {"rgb": (H, W, 3) uint8, "ycbcr": (H, W, 3) float64, "channels": get_six_channels(rgb)}
    """
    return {"rgb": rgb, "ycbcr": rgb_to_ycbcr(rgb), "channels": get_six_channels(rgb)}