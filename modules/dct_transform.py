"""Transformasi DCT-II 2D ortho berbasis blok 8x8 serta ekstraksi/penggantian koefisien."""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.fft import dctn, idctn

logger = logging.getLogger(__name__)

# Konfigurasi Default
DEFAULT_BLOCK_SIZE: int = 8
DEFAULT_COEFF_POSITION: Tuple[int, int] = (2, 3)
DCT_TYPE: int = 2
DCT_NORM: str = "ortho"


# Pembagian Blok
def divide_into_blocks(
    image: np.ndarray,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> List[List[np.ndarray]]:
    """Membagi matriks 2D menjadi grid blok non-overlapping berukuran block_size x block_size."""
    if not isinstance(image, np.ndarray) or image.ndim != 2:
        raise TypeError(
            f"divide_into_blocks membutuhkan ndarray 2D, diterima shape "
            f"{getattr(image, 'shape', '?')} ({type(image).__name__})."
        )
    if block_size < 1:
        raise ValueError(f"block_size harus >= 1, diterima {block_size}.")

    h, w = image.shape
    if h % block_size != 0:
        raise ValueError(
            f"Tinggi matriks ({h}) tidak habis dibagi block_size ({block_size}). "
            f"Pastikan LL memiliki dimensi yang kompatibel."
        )
    if w % block_size != 0:
        raise ValueError(
            f"Lebar matriks ({w}) tidak habis dibagi block_size ({block_size}). "
            f"Pastikan LL memiliki dimensi yang kompatibel."
        )

    img_f64 = image.astype(np.float64)
    grid_h = h // block_size
    grid_w = w // block_size

    blocks: List[List[np.ndarray]] = []
    for gi in range(grid_h):
        row_blocks: List[np.ndarray] = []
        for gj in range(grid_w):
            r0, r1 = gi * block_size, (gi + 1) * block_size
            c0, c1 = gj * block_size, (gj + 1) * block_size
            row_blocks.append(img_f64[r0:r1, c0:c1].copy())
        blocks.append(row_blocks)

    logger.debug(
        "divide_into_blocks: %d×%d → %d×%d blok (total %d).",
        h, w, grid_h, grid_w, grid_h * grid_w,
    )
    return blocks


# DCT & IDCT Per Blok
def apply_dct(
    block: np.ndarray,
    norm: str = DCT_NORM,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> np.ndarray:
    if not isinstance(block, np.ndarray) or block.ndim != 2:
        raise ValueError(
            f"apply_dct membutuhkan ndarray 2D, diterima shape "
            f"{getattr(block, 'shape', '?')}."
        )
    if block.shape != (block_size, block_size):
        raise ValueError(
            f"Ukuran blok harus ({block_size}, {block_size}), "
            f"diterima {block.shape}."
        )
    return dctn(block.astype(np.float64), type=DCT_TYPE, norm=norm, axes=(0, 1))


def inverse_dct(
    coefficients: np.ndarray,
    norm: str = DCT_NORM,
) -> np.ndarray:
    if not isinstance(coefficients, np.ndarray) or coefficients.ndim != 2:
        raise ValueError(
            f"inverse_dct membutuhkan ndarray 2D, diterima "
            f"{getattr(coefficients, 'shape', '?')}."
        )
    return idctn(
        coefficients.astype(np.float64),
        type=DCT_TYPE,
        norm=norm,
        axes=(0, 1),
    )


# DCT & IDCT Seluruh Blok
def apply_dct_blocks(
    image: np.ndarray,
    block_size: int = DEFAULT_BLOCK_SIZE,
    norm: str = DCT_NORM,
) -> List[List[np.ndarray]]:
    spatial_blocks = divide_into_blocks(image, block_size=block_size)
    grid_h = len(spatial_blocks)
    grid_w = len(spatial_blocks[0]) if grid_h > 0 else 0

    dct_blocks: List[List[np.ndarray]] = []
    for gi in range(grid_h):
        row_dct: List[np.ndarray] = []
        for gj in range(grid_w):
            row_dct.append(apply_dct(spatial_blocks[gi][gj], norm=norm, block_size=block_size))
        dct_blocks.append(row_dct)

    logger.debug(
        "apply_dct_blocks: %d×%d blok selesai di-DCT.",
        grid_h, grid_w,
    )
    return dct_blocks


def inverse_dct_blocks(
    dct_blocks: List[List[np.ndarray]],
    norm: str = DCT_NORM,
) -> np.ndarray:
    if not dct_blocks or not dct_blocks[0]:
        raise ValueError("dct_blocks kosong.")

    grid_h = len(dct_blocks)
    grid_w = len(dct_blocks[0])
    block_size = dct_blocks[0][0].shape[0]

    h_out = grid_h * block_size
    w_out = grid_w * block_size
    reconstructed = np.zeros((h_out, w_out), dtype=np.float64)

    for gi in range(grid_h):
        for gj in range(grid_w):
            r0, r1 = gi * block_size, (gi + 1) * block_size
            c0, c1 = gj * block_size, (gj + 1) * block_size
            reconstructed[r0:r1, c0:c1] = inverse_dct(dct_blocks[gi][gj], norm=norm)

    logger.debug("inverse_dct_blocks: rekonstruksi selesai, shape %s.", reconstructed.shape)
    return reconstructed


# Seleksi & Penggantian Koefisien
def get_selected_coefficients(
    dct_blocks: List[List[np.ndarray]],
    position: Tuple[int, int] = DEFAULT_COEFF_POSITION,
) -> np.ndarray:
    """Mengambil koefisien DCT pada posisi (row, col) dari setiap blok."""
    if not dct_blocks or not dct_blocks[0]:
        raise ValueError("dct_blocks kosong.")

    grid_h = len(dct_blocks)
    grid_w = len(dct_blocks[0])
    block_size = dct_blocks[0][0].shape[0]
    row, col = position

    if row >= block_size or col >= block_size or row < 0 or col < 0:
        raise IndexError(
            f"Posisi koefisien {position} di luar ukuran blok {block_size}×{block_size}."
        )

    selected = np.zeros((grid_h, grid_w), dtype=np.float64)
    for gi in range(grid_h):
        for gj in range(grid_w):
            selected[gi, gj] = dct_blocks[gi][gj][row, col]

    logger.debug(
        "get_selected_coefficients: posisi %s, output shape %s.",
        position, selected.shape,
    )
    return selected


def replace_selected_coefficients(
    dct_blocks: List[List[np.ndarray]],
    modified_coefficients: np.ndarray,
    block_indices: List[Tuple[int, int]],
    position: Tuple[int, int] = DEFAULT_COEFF_POSITION,
) -> List[List[np.ndarray]]:
    """Mengembalikan salinan dct_blocks dengan koefisien pada block_indices dan position diganti."""
    if not dct_blocks or not dct_blocks[0]:
        raise ValueError("dct_blocks kosong.")

    grid_h = len(dct_blocks)
    grid_w = len(dct_blocks[0])
    block_size = dct_blocks[0][0].shape[0]
    row, col = position

    if row >= block_size or col >= block_size or row < 0 or col < 0:
        raise IndexError(
            f"Posisi {position} di luar ukuran blok {block_size}×{block_size}."
        )

    mod_flat = np.asarray(modified_coefficients, dtype=np.float64).ravel()
    n_mod = len(mod_flat)
    n_idx = len(block_indices)

    if n_mod != n_idx:
        raise ValueError(
            f"Jumlah modified_coefficients ({n_mod}) harus sama dengan "
            f"jumlah block_indices ({n_idx})."
        )

    new_blocks: List[List[np.ndarray]] = [
        [dct_blocks[gi][gj].copy() for gj in range(grid_w)]
        for gi in range(grid_h)
    ]

    for k, (gi, gj) in enumerate(block_indices):
        if gi < 0 or gi >= grid_h or gj < 0 or gj >= grid_w:
            raise IndexError(
                f"Indeks blok ({gi}, {gj}) di luar grid {grid_h}×{grid_w}."
            )
        new_blocks[gi][gj][row, col] = mod_flat[k]

    logger.debug(
        "replace_selected_coefficients: %d koefisien diganti pada posisi %s.",
        n_idx, position,
    )
    return new_blocks
