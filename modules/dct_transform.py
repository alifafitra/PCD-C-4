"""
dct_transform.py - DCT 2D berbasis blok 8×8 pada sub-band LL (Package 02).

Tanggung jawab modul:
    * Membagi matriks LL menjadi blok 8×8 non-overlapping.
    * DCT Type-II, normalisasi ortho, 2D pada setiap blok.
    * Inverse DCT (IDCT) per blok dan rekonstruksi matriks.
    * Pengambilan satu koefisien per blok pada posisi (row, col) yang dikonfigurasi.
    * Penggantian koefisien pada blok-blok terpilih (untuk proses embedding).

Matematika DCT-II ortho (1D, N poin):
    X[k] = s[k] * Σ_{n=0}^{N-1} x[n] * cos(π(2n+1)k / (2N))
    s[0] = √(1/N),  s[k>0] = √(2/N)

    Untuk 2D blok: DCT-2D = DCT-1D baris × DCT-1D kolom (separable).

Implementasi: scipy.fft.dctn / idctn dengan type=2, norm='ortho'.

Posisi koefisien default: (2, 3) — frekuensi menengah-rendah.
    * Bukan DC (0,0) karena modifikasi DC akan terlihat secara visual.
    * Frekuensi (2,3) cukup robust terhadap kompresi JPEG ringan.

Dependencies:
    numpy, scipy (scipy.fft.dctn, scipy.fft.idctn)

Kompatibilitas:
    * Input matriks harus 2D float64.
    * Dimensi harus habis dibagi block_size (tidak ada padding otomatis).
    * Output dct_blocks berformat list of list (grid_rows × grid_cols × ndarray 8×8).
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.fft import dctn, idctn

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Konstanta default
# ---------------------------------------------------------------------------
DEFAULT_BLOCK_SIZE: int = 8
DEFAULT_COEFF_POSITION: Tuple[int, int] = (2, 3)
DCT_TYPE: int = 2
DCT_NORM: str = "ortho"


# ===========================================================================
# A. Pembagian Matriks Menjadi Blok
# ===========================================================================

def divide_into_blocks(
    image: np.ndarray,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> List[List[np.ndarray]]:
    """
    Membagi matriks 2D menjadi blok-blok non-overlapping berukuran block_size×block_size.

    Format output:
        List[List[ndarray]] berukuran (grid_H, grid_W).
        dct_blocks[i][j] = blok baris ke-i, kolom ke-j, shape (block_size, block_size).

        Urutan blok:
            i=0,j=0  i=0,j=1  ...  i=0,j=(grid_W-1)   ← baris atas (raster)
            i=1,j=0  ...
            ...
            i=(grid_H-1),j=(grid_W-1)                  ← blok kanan bawah

        Untuk LL 512×512, block_size=8:
            grid_H = grid_W = 64
            Total blok = 64 × 64 = 4.096
            Urutan raster: blok ke-k = baris k//64, kolom k%64.

    Args:
        image     : matriks 2D float64, shape (H, W).
        block_size: ukuran blok persegi (default 8).

    Returns:
        List[List[ndarray]], shape (grid_H, grid_W), setiap elemen (block_size, block_size) float64.

    Raises:
        TypeError : image bukan ndarray 2D.
        ValueError: dimensi tidak habis dibagi block_size.
    """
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


# ===========================================================================
# B. DCT 2D Satu Blok
# ===========================================================================

def apply_dct(
    block: np.ndarray,
    norm: str = DCT_NORM,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> np.ndarray:
    """
    Melakukan DCT Type-II 2D pada satu blok.

    Gunakan scipy.fft.dctn dengan type=2 (DCT-II) dan norm='ortho'.
    dctn(x, type=2, norm='ortho', axes=[0,1]) adalah DCT 2D separable:
        Y = DCT_col( DCT_row(X) )

    Args:
        block     : blok 2D float64, shape (block_size, block_size).
        norm      : normalisasi DCT (default 'ortho').
        block_size: ukuran blok yang diharapkan (untuk validasi).

    Returns:
        Blok koefisien DCT, shape (block_size, block_size) float64.

    Raises:
        ValueError: dimensi blok tidak sesuai.
    """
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
    # DCT 2D: type=2, norm='ortho', axes=(0,1)
    return dctn(block.astype(np.float64), type=DCT_TYPE, norm=norm, axes=(0, 1))


# ===========================================================================
# C. Inverse DCT 2D Satu Blok
# ===========================================================================

def inverse_dct(
    coefficients: np.ndarray,
    norm: str = DCT_NORM,
) -> np.ndarray:
    """
    Melakukan inverse DCT Type-II 2D (IDCT-II) pada satu blok koefisien.

    IDCT-II ortho adalah kebalikan matematis DCT-II ortho:
        IDCT( DCT(x) ) ≈ x  (dengan error numerik ≈ 1e-14)

    Args:
        coefficients: blok koefisien DCT 2D, shape (block_size, block_size).
        norm        : normalisasi (default 'ortho').

    Returns:
        Blok citra hasil rekonstruksi, shape sama, float64.
    """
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


# ===========================================================================
# D. DCT Seluruh Blok (Forward)
# ===========================================================================

def apply_dct_blocks(
    image: np.ndarray,
    block_size: int = DEFAULT_BLOCK_SIZE,
    norm: str = DCT_NORM,
) -> List[List[np.ndarray]]:
    """
    Membagi matriks menjadi blok lalu melakukan DCT pada setiap blok.

    Urutan blok dipertahankan: grid raster (baris atas → bawah, kiri → kanan).

    Args:
        image     : matriks 2D float64, shape (H, W). Harus habis dibagi block_size.
        block_size: ukuran blok (default 8).
        norm      : normalisasi DCT (default 'ortho').

    Returns:
        List[List[ndarray]] (grid_H, grid_W), setiap elemen koefisien DCT
        (block_size, block_size) float64.
        Contoh akses: dct_blocks[i][j] = koefisien blok baris i, kolom j.

    Raises:
        TypeError / ValueError: lihat divide_into_blocks.
    """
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


# ===========================================================================
# E. Inverse DCT Seluruh Blok → Rekonstruksi Matriks
# ===========================================================================

def inverse_dct_blocks(
    dct_blocks: List[List[np.ndarray]],
    norm: str = DCT_NORM,
) -> np.ndarray:
    """
    Melakukan inverse DCT pada setiap blok lalu merakitnya kembali menjadi matriks.

    Args:
        dct_blocks: List[List[ndarray]] (grid_H, grid_W), koefisien DCT per blok.
        norm      : normalisasi (default 'ortho').

    Returns:
        Matriks 2D float64 hasil rekonstruksi, shape (H, W) =
        (grid_H × block_size, grid_W × block_size).

    Raises:
        ValueError: grid kosong atau blok memiliki dimensi tidak konsisten.
    """
    if not dct_blocks or not dct_blocks[0]:
        raise ValueError("dct_blocks kosong.")

    grid_h = len(dct_blocks)
    grid_w = len(dct_blocks[0])
    block_size = dct_blocks[0][0].shape[0]  # asumsi blok persegi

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


# ===========================================================================
# F. Pengambilan Koefisien Terpilih
# ===========================================================================

def get_selected_coefficients(
    dct_blocks: List[List[np.ndarray]],
    position: Tuple[int, int] = DEFAULT_COEFF_POSITION,
) -> np.ndarray:
    """
    Mengambil satu koefisien DCT pada posisi (row, col) dari setiap blok.

    Posisi default: (2, 3) — frekuensi menengah-rendah, bukan DC.
    Posisi ini harus KONSISTEN antara embedding dan extraction.

    Args:
        dct_blocks: List[List[ndarray]] (grid_H, grid_W).
        position  : (row, col) posisi koefisien dalam blok 8×8.

    Returns:
        ndarray shape (grid_H, grid_W) float64.
        Contoh untuk LL 512×512: shape (64, 64) → 4.096 koefisien.
        Untuk 1.024 blok embedding (blok 0..1023 raster):
            koefisien embedding = hasil[:32, :32] jika menggunakan blok pertama 32×32.

    Raises:
        IndexError: posisi di luar ukuran blok.
        ValueError: dct_blocks kosong.
    """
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


# ===========================================================================
# G. Penggantian Koefisien Terpilih
# ===========================================================================

def replace_selected_coefficients(
    dct_blocks: List[List[np.ndarray]],
    modified_coefficients: np.ndarray,
    block_indices: List[Tuple[int, int]],
    position: Tuple[int, int] = DEFAULT_COEFF_POSITION,
) -> List[List[np.ndarray]]:
    """
    Mengganti koefisien DCT pada posisi tertentu di blok-blok terpilih.

    Hanya koefisien pada (row, col) = position di blok-blok yang ada dalam
    block_indices yang dimodifikasi. Semua koefisien lain TIDAK berubah.

    Proses ini BUKAN implementasi QIM. Fungsi ini hanya menerima koefisien
    yang sudah dimodifikasi oleh package QIM (anggota tim lain) dan
    memasukkannya kembali ke struktur dct_blocks.

    Args:
        dct_blocks           : List[List[ndarray]] (grid_H, grid_W) — TIDAK dimodifikasi in-place;
                               fungsi mengembalikan salinan baru.
        modified_coefficients: ndarray 1D (n_embedding,) atau 2D (wm_H, wm_W),
                               berisi koefisien baru. Jumlah elemen harus == len(block_indices).
        block_indices        : list of (gi, gj) — indeks grid blok yang akan dimodifikasi.
                               Jumlah harus == jumlah elemen modified_coefficients.
        position             : (row, col) posisi koefisien dalam blok (default (2,3)).

    Returns:
        List[List[ndarray]] baru (deep copy) dengan koefisien yang sudah diganti.
        Blok yang tidak ada dalam block_indices tetap IDENTIK dengan aslinya.

    Raises:
        ValueError: jumlah modified_coefficients ≠ len(block_indices).
        IndexError: (gi, gj) di block_indices di luar grid.
    """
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

    # Flatten modified_coefficients → 1D
    mod_flat = np.asarray(modified_coefficients, dtype=np.float64).ravel()
    n_mod = len(mod_flat)
    n_idx = len(block_indices)

    if n_mod != n_idx:
        raise ValueError(
            f"Jumlah modified_coefficients ({n_mod}) harus sama dengan "
            f"jumlah block_indices ({n_idx})."
        )

    # Deep copy seluruh struktur agar aslinya tidak berubah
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
