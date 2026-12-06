"""
Konversi ruang warna RGB dan YCbCr (ITU-R BT.601 full-range) serta pemisahan 6 channel.
Menggunakan NumPy secara langsung agar urutan channel tetap (Y, Cb, Cr) dalam float64.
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


# Validasi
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


# Konversi Warna
def rgb_to_ycbcr(rgb: np.ndarray) -> np.ndarray:
    """Mengonversi RGB [0..255] ke YCbCr float64 dengan urutan (Y, Cb, Cr)."""
    _check_color_image(rgb, "RGB")
    if rgb.min() < 0 or rgb.max() > 255:
        raise ValueError(f"Nilai RGB harus dalam [0, 255], diterima [{rgb.min()}, {rgb.max()}]")
    return rgb.astype(np.float64) @ _FORWARD.T + _OFFSET


def ycbcr_to_rgb(ycbcr: np.ndarray, clip: bool = False) -> np.ndarray:
    """Mengonversi YCbCr (Y, Cb, Cr) ke RGB float64 tanpa pembulatan."""
    _check_color_image(ycbcr, "YCbCr")
    rgb = (ycbcr.astype(np.float64) - _OFFSET) @ _INVERSE.T
    return np.clip(rgb, 0.0, 255.0) if clip else rgb


def ycbcr_to_rgb_uint8(ycbcr: np.ndarray) -> np.ndarray:
    """Mengonversi YCbCr ke RGB uint8 dengan clipping [0, 255] dan pembulatan."""
    return np.rint(ycbcr_to_rgb(ycbcr, clip=True)).astype(np.uint8)


# Pemisahan
def split_rgb(rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    _check_color_image(rgb, "RGB")
    return tuple(np.ascontiguousarray(rgb[:, :, i]) for i in range(3))


def split_ycbcr(ycbcr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    _check_color_image(ycbcr, "YCbCr")
    return tuple(np.ascontiguousarray(ycbcr[:, :, i]) for i in range(3))


# Penggabungan
def _merge(a: np.ndarray, b: np.ndarray, c: np.ndarray, names: str) -> np.ndarray:
    for arr, n in zip((a, b, c), names):
        _check_plane(arr, n)
    if not (a.shape == b.shape == c.shape):
        raise ValueError(f"Shape channel {names} harus sama: {a.shape}, {b.shape}, {c.shape}")
    if not (a.dtype == b.dtype == c.dtype):
        raise ValueError(f"dtype channel {names} harus sama: {a.dtype}, {b.dtype}, {c.dtype}")
    return np.stack((a, b, c), axis=-1)


def merge_rgb(r: np.ndarray, g: np.ndarray, b: np.ndarray) -> np.ndarray:
    return _merge(r, g, b, "RGB")


def merge_ycbcr(y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    return _merge(y, cb, cr, "YCbCr")


def replace_channel_in_rgb(
    host_rgb: np.ndarray,
    channel_data: np.ndarray,
    color_space: str,
    channel: str,
) -> np.ndarray:
    """Merakit citra RGB uint8 utuh dengan mengganti satu channel RGB atau YCbCr."""
    if color_space == "RGB":
        parts = list(split_rgb(host_rgb))
        parts[config.RGB_CHANNELS.index(channel)] = channel_data
        return merge_rgb(*parts)
    if color_space == "YCbCr":
        parts = list(split_ycbcr(rgb_to_ycbcr(host_rgb)))
        parts[config.YCBCR_CHANNELS.index(channel)] = np.asarray(channel_data, dtype=np.float64)
        return ycbcr_to_rgb_uint8(merge_ycbcr(*parts))
    raise ValueError(f"Ruang warna tidak dikenal: {color_space!r}")


# Enam Channel
def get_six_channels(rgb: np.ndarray) -> "OrderedDict[str, np.ndarray]":
    """Menghasilkan OrderedDict berisi channel R, G, B (uint8) dan Y, Cb, Cr (float64)."""
    ycbcr = rgb_to_ycbcr(rgb)
    r, g, b = split_rgb(rgb)
    y, cb, cr = split_ycbcr(ycbcr)
    channels = OrderedDict()
    for key, arr in zip(config.ALL_CHANNELS, (r, g, b, y, cb, cr)):
        channels[key] = arr
    return channels


def get_color_package(rgb: np.ndarray) -> Dict:
    """Mengembalikan dict berisi rgb, ycbcr, dan 6 channel terpisah."""
    return {"rgb": rgb, "ycbcr": rgb_to_ycbcr(rgb), "channels": get_six_channels(rgb)}