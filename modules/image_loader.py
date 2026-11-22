"""
image_loader.py - Membaca dan memvalidasi citra input (Anggota 1).

Konvensi output:
    * Semua citra dikembalikan sebagai np.ndarray uint8, urutan channel RGB.
    * Bentuk output selalu (H, W, 3), apa pun format file aslinya:
        - grayscale        -> direplikasi ke 3 channel
        - RGBA / BGRA      -> alpha DIGABUNGKAN di atas latar putih (bukan dibuang),
                              sehingga area transparan menjadi putih
        - 16-bit per kanal -> diskalakan ke 8-bit (nilai / 257)
    * Pembacaan memakai np.fromfile + cv2.imdecode sehingga path Windows yang
      mengandung spasi atau karakter non-ASCII tetap aman (cv2.imread tidak).
"""
from pathlib import Path
from typing import List, Optional, Union

import cv2
import numpy as np

import config

PathLike = Union[str, Path]


class UnsupportedImageFormatError(ValueError):
    """Ekstensi file tidak termasuk config.SUPPORTED_EXTENSIONS."""


class ImageReadError(RuntimeError):
    """File ada, tetapi isinya tidak dapat didekode menjadi citra."""


# ------------------------------------------------------------------ utilitas
def _resolve_path(path: PathLike, base_dir: Path) -> Path:
    """Nama file polos ("lena.png") dicari di base_dir; path lain dipakai apa adanya."""
    p = Path(path)
    if p.is_absolute() or p.parent != Path("."):
        return p
    return Path(base_dir) / p


def check_image_file(path: PathLike) -> Path:
    """
    Memastikan file ada dan berekstensi didukung.

    Raises:
        FileNotFoundError: file tidak ditemukan.
        UnsupportedImageFormatError: ekstensi tidak didukung.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"File citra tidak ditemukan: {p}")
    if p.suffix.lower() not in config.SUPPORTED_EXTENSIONS:
        raise UnsupportedImageFormatError(
            f"Format '{p.suffix}' tidak didukung ({p.name}). "
            f"Format yang didukung: {', '.join(config.SUPPORTED_EXTENSIONS)}"
        )
    return p


def list_images(directory: PathLike) -> List[Path]:
    """Daftar file citra berekstensi didukung di `directory`, terurut menurut nama."""
    d = Path(directory)
    if not d.is_dir():
        raise FileNotFoundError(f"Folder tidak ditemukan: {d}")
    exts = set(config.SUPPORTED_EXTENSIONS)
    return sorted(f for f in d.iterdir() if f.is_file() and f.suffix.lower() in exts)


def list_host_images(host_dir: Optional[PathLike] = None) -> List[Path]:
    """Daftar citra host di dataset/host/ (atau `host_dir`)."""
    return list_images(host_dir or config.DATASET_HOST_DIR)


def list_watermark_images(watermark_dir: Optional[PathLike] = None) -> List[Path]:
    """Daftar citra watermark di dataset/watermark/ (atau `watermark_dir`)."""
    return list_images(watermark_dir or config.DATASET_WATERMARK_DIR)


# ------------------------------------------------------------------- dekode
def _to_uint8(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8:
        return img
    if img.dtype == np.uint16:
        return np.rint(img.astype(np.float64) / 257.0).astype(np.uint8)
    raise ImageReadError(f"Tipe data piksel tidak didukung: {img.dtype}")


def _decode(path: Path) -> np.ndarray:
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError as exc:
        raise ImageReadError(f"Gagal membuka file {path}: {exc}") from exc
    if data.size == 0:
        raise ImageReadError(f"File kosong: {path}")
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ImageReadError(f"File bukan citra yang valid / rusak: {path}")
    return img


def _to_rgb_uint8(img: np.ndarray, path: Path) -> np.ndarray:
    """Normalisasi hasil cv2.imdecode (gray/BGR/BGRA, uint8/uint16) ke RGB uint8 (H, W, 3)."""
    img = _to_uint8(img)
    if img.ndim == 2:
        rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.ndim == 3 and img.shape[2] == 1:
        rgb = cv2.cvtColor(img[:, :, 0], cv2.COLOR_GRAY2RGB)
    elif img.ndim == 3 and img.shape[2] == 3:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)   # OpenCV: BGR -> konvensi RGB
    elif img.ndim == 3 and img.shape[2] == 4:
        alpha = img[:, :, 3:4].astype(np.float64) / 255.0
        bgr = img[:, :, :3].astype(np.float64)
        blended = bgr * alpha + 255.0 * (1.0 - alpha)   # komposit di atas putih
        rgb = cv2.cvtColor(np.rint(blended).astype(np.uint8), cv2.COLOR_BGR2RGB)
    else:
        raise ImageReadError(f"Jumlah channel tidak didukung ({img.shape}): {path}")
    return np.ascontiguousarray(rgb, dtype=np.uint8)


# --------------------------------------------------------------- fungsi publik
def load_image_rgb(path: PathLike) -> np.ndarray:
    """
    Membaca satu file citra dan mengembalikannya sebagai RGB uint8.

    Returns:
        np.ndarray, shape (H, W, 3), dtype uint8, urutan channel R, G, B.

    Raises:
        FileNotFoundError, UnsupportedImageFormatError, ImageReadError.
    """
    p = check_image_file(path)
    return _to_rgb_uint8(_decode(p), p)


def load_host_image(name_or_path: PathLike, host_dir: Optional[PathLike] = None) -> np.ndarray:
    """
    Membaca citra host. Nama file polos dicari di dataset/host/ (config.DATASET_HOST_DIR).

    Returns:
        Host RGB, shape (H, W, 3), uint8.
    """
    base = Path(host_dir) if host_dir else config.DATASET_HOST_DIR
    return load_image_rgb(_resolve_path(name_or_path, base))


def load_watermark_image(name_or_path: PathLike, watermark_dir: Optional[PathLike] = None) -> np.ndarray:
    """
    Membaca citra watermark ASLI (belum diproses). Nama file polos dicari di
    dataset/watermark/. Dikembalikan RGB uint8 (H, W, 3); konversi grayscale,
    resize, dan binarisasi dilakukan di preprocessing.preprocess_watermark().
    """
    base = Path(watermark_dir) if watermark_dir else config.DATASET_WATERMARK_DIR
    return load_image_rgb(_resolve_path(name_or_path, base))