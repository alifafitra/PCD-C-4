"""Preprocessing citra host (validasi) dan watermark (grayscale, resize, binarisasi)."""
import warnings
from typing import Dict, Optional, Tuple, Union

import cv2
import numpy as np

import config

_INTERPOLATION = {
    "area": cv2.INTER_AREA,
    "linear": cv2.INTER_LINEAR,
    "cubic": cv2.INTER_CUBIC,
    "nearest": cv2.INTER_NEAREST,
}


# Host
def validate_host_image(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray):
        raise TypeError(f"Host harus np.ndarray, bukan {type(image).__name__}")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Host harus berbentuk (H, W, 3), diterima {image.shape}")
    if image.dtype != config.HOST_DTYPE:
        raise ValueError(f"Host harus bertipe {np.dtype(config.HOST_DTYPE)}, diterima {image.dtype}")
    if image.shape[0] < 1 or image.shape[1] < 1:
        raise ValueError(f"Dimensi host tidak valid: {image.shape}")


def get_image_info(image: np.ndarray) -> Dict:
    return {
        "shape": tuple(image.shape),
        "height": int(image.shape[0]),
        "width": int(image.shape[1]),
        "dtype": str(image.dtype),
        "min": float(image.min()),
        "max": float(image.max()),
    }


def preprocess_host(image: np.ndarray) -> np.ndarray:
    """Memvalidasi citra host dan mengembalikan salinan RGB uint8 tanpa mengubah ukuran."""
    validate_host_image(image)
    return image.copy()


def check_transform_compatibility(
    image: np.ndarray,
    dwt_level: Optional[int] = None,
    block_size: Optional[int] = None,
    n_bits: Optional[int] = None,
) -> Dict:
    """Memeriksa kecocokan dimensi host terhadap parameter DWT dan blok DCT."""
    level = config.DWT_LEVEL if dwt_level is None else dwt_level
    block = config.DCT_BLOCK_SIZE if block_size is None else block_size
    bits = (config.WATERMARK_SIZE[0] * config.WATERMARK_SIZE[1]) if n_bits is None else n_bits
    h, w = image.shape[:2]
    factor = 2 ** level
    dwt_ok = (h % factor == 0) and (w % factor == 0)
    sh, sw = h // factor, w // factor
    block_ok = (sh % block == 0) and (sw % block == 0)
    n_blocks = (sh // block) * (sw // block)
    return {
        "height": h, "width": w,
        "dwt_level": level, "dct_block_size": block,
        "divisible_for_dwt": dwt_ok,
        "subband_shape": (sh, sw),
        "divisible_for_dct_blocks": block_ok,
        "n_blocks": n_blocks,
        "n_bits_required": bits,
        "capacity_ok_1bit_per_block": n_blocks >= bits,
    }


def adjust_to_multiple(image: np.ndarray, multiple: int, mode: str = "crop") -> Tuple[np.ndarray, Tuple[int, int]]:
    """Menyesuaikan dimensi citra agar menjadi kelipatan `multiple` ('crop' atau 'pad')."""
    if multiple < 1:
        raise ValueError("multiple harus >= 1")
    h, w = image.shape[:2]
    if mode == "crop":
        nh, nw = (h // multiple) * multiple, (w // multiple) * multiple
        if nh == 0 or nw == 0:
            raise ValueError("Citra lebih kecil dari satu kelipatan; tidak bisa di-crop")
        out = image[:nh, :nw].copy()
    elif mode == "pad":
        ph, pw = (-h) % multiple, (-w) % multiple
        pad = ((0, ph), (0, pw)) + ((0, 0),) * (image.ndim - 2)
        out = np.pad(image, pad, mode="reflect")
    else:
        raise ValueError("mode harus 'crop' atau 'pad'")
    return out, (h, w)


# Watermark
def to_grayscale(image: np.ndarray) -> np.ndarray:
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
        raise ValueError("Watermark harus np.ndarray uint8")
    if image.ndim == 2:
        return image.copy()
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    raise ValueError(f"Watermark harus (H, W) atau (H, W, 3), diterima {image.shape}")


def pad_to_square(image: np.ndarray, pad_value: int = 255) -> np.ndarray:
    """Menambahkan padding ke sisi terpendek agar citra berbentuk bujur sangkar."""
    if not isinstance(image, np.ndarray) or image.ndim not in (2, 3):
        raise ValueError("pad_to_square membutuhkan array 2D atau 3D")
    h, w = image.shape[:2]
    if h == w:
        return image.copy()
    side = max(h, w)
    top = (side - h) // 2
    bottom = side - h - top
    left = (side - w) // 2
    right = side - w - left
    if image.ndim == 2:
        return np.pad(image, ((top, bottom), (left, right)), mode="constant", constant_values=pad_value)
    return np.pad(
        image,
        ((top, bottom), (left, right), (0, 0)),
        mode="constant",
        constant_values=pad_value,
    )


def resize_watermark(
    gray: np.ndarray,
    size: Optional[Tuple[int, int]] = None,
    interpolation: Optional[str] = None,
    keep_aspect: Optional[bool] = None,
    pad_value: int = 255,
) -> np.ndarray:
    if gray.ndim != 2:
        raise ValueError("resize_watermark membutuhkan citra grayscale 2D")
    th, tw = size or config.WATERMARK_SIZE
    name = interpolation or config.WATERMARK_INTERPOLATION
    if name not in _INTERPOLATION:
        raise ValueError(f"Interpolasi '{name}' tidak dikenal: {list(_INTERPOLATION)}")
    use_aspect = getattr(config, "WATERMARK_KEEP_ASPECT", True) if keep_aspect is None else keep_aspect
    src = pad_to_square(gray, pad_value=pad_value) if (use_aspect and th == tw) else gray
    if src.shape == (th, tw):
        return src.copy()
    return cv2.resize(src, (tw, th), interpolation=_INTERPOLATION[name])  # dsize = (lebar, tinggi)


def binarize_watermark(
    gray: np.ndarray,
    method: Optional[str] = None,
    fixed_threshold: Optional[int] = None,
    white_is_one: Optional[bool] = None,
    return_threshold: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, float]]:
    """Mengonversi citra grayscale uint8 menjadi matriks biner {0, 1}."""
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError("binarize_watermark membutuhkan grayscale 2D uint8")
    method = method or config.WATERMARK_THRESHOLD_METHOD
    fixed = config.WATERMARK_FIXED_THRESHOLD if fixed_threshold is None else fixed_threshold
    white_one = config.WATERMARK_WHITE_IS_ONE if white_is_one is None else white_is_one

    if method == "otsu":
        thr, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        bright = mask > 0
    elif method == "fixed":
        thr = float(fixed)
        bright = gray > fixed
    else:
        raise ValueError("method harus 'otsu' atau 'fixed'")

    binary = bright.astype(np.uint8) if white_one else (~bright).astype(np.uint8)
    if binary.min() == binary.max():
        warnings.warn("Watermark biner konstan (semua 0 atau semua 1): tidak membawa informasi.", stacklevel=2)
    return (binary, float(thr)) if return_threshold else binary


def validate_binary_watermark(wm: np.ndarray) -> None:
    if not isinstance(wm, np.ndarray):
        raise TypeError("Watermark biner harus np.ndarray")
    if wm.shape != tuple(config.WATERMARK_SIZE):
        raise ValueError(f"Shape watermark harus {tuple(config.WATERMARK_SIZE)}, diterima {wm.shape}")
    if wm.dtype != np.uint8:
        raise ValueError(f"dtype watermark harus uint8, diterima {wm.dtype}")
    bad = np.setdiff1d(np.unique(wm), np.array(config.WATERMARK_BINARY_VALUES, dtype=np.uint8))
    if bad.size:
        raise ValueError(f"Watermark hanya boleh bernilai 0/1, ditemukan {bad.tolist()}")


def preprocess_watermark(image: np.ndarray, return_steps: bool = False) -> Union[np.ndarray, Dict]:
    """Pipeline preprocessing watermark: grayscale -> pad -> resize -> binarisasi -> validasi."""
    gray = to_grayscale(image)
    use_aspect = getattr(config, "WATERMARK_KEEP_ASPECT", True)
    padded = pad_to_square(gray, pad_value=255) if use_aspect else gray.copy()
    resized = resize_watermark(padded, keep_aspect=False)
    binary, thr = binarize_watermark(resized, return_threshold=True)
    validate_binary_watermark(binary)
    if return_steps:
        return {"gray": gray, "padded": padded, "resized": resized, "binary": binary, "threshold": thr}
    return binary


def binary_to_display(wm: np.ndarray) -> np.ndarray:
    """Mengonversi watermark biner {0, 1} ke rentang tampilan {0, 255} uint8."""
    validate_binary_watermark(wm)
    return (wm * 255).astype(np.uint8)


def display_to_binary(img: np.ndarray) -> np.ndarray:
    """Mengonversi citra tampilan [0..255] ke biner {0, 1} uint8."""
    return (np.asarray(img) > 127).astype(np.uint8)