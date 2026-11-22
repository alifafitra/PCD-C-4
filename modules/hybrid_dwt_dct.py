"""
hybrid_dwt_dct.py - Pipeline Hybrid DWT-DCT untuk watermarking digital (Package 02).

Tanggung jawab modul:
    * Menghubungkan dwt_haar.py dan dct_transform.py menjadi pipeline embedding/extraction.
    * Menyiapkan 1.024 koefisien DCT untuk proses QIM oleh package lain.
    * Merekonstruksi kanal dari koefisien yang sudah dimodifikasi QIM.
    * Menyediakan extraction koefisien secara BLIND (tanpa host asli).
    * Validasi roundtrip transformasi.
    * Pengujian penggantian koefisien dengan data dummy.

Alur Embedding:
    kanal (H, W)
    → Haar DWT level-1 → (LL, LH, HL, HH) sub-bands
    → DCT 8×8 pada LL → dct_blocks (64×64 blok untuk LL 512×512)
    → pilih 1.024 blok pertama (raster order) → koefisien (32, 32) @ posisi (2,3)
    → [QIM embedding oleh package lain] → modified_coefficients (32, 32)
    → replace_selected_coefficients → dct_blocks termodifikasi
    → inverse DCT → LL_modified
    → inverse Haar DWT (dengan LH, HL, HH asli) → kanal termodifikasi

Alur Extraction (BLIND):
    kanal_watermarked (H, W) [atau hasil serangan]
    → Haar DWT level-1 → LL_w
    → DCT 8×8 pada LL_w → dct_blocks_w
    → pilih 1.024 blok pertama (STRATEGI SAMA) → koefisien (32, 32)
    → [QIM extraction oleh package lain]

Strategi Pemilihan Blok:
    Raster order — blok dipilih berdasarkan urutan kiri-ke-kanan, atas-ke-bawah.
    Untuk LL 512×512 → grid 64×64 blok → 4.096 blok total:
        1.024 blok pertama: indeks (gi, gj) untuk gi=0..15, gj=0..63
        (raster order: gi=0,gj=0 → gi=0,gj=63 → gi=1,gj=0 → ... → gi=15,gj=63)

    Rincian: 1.024 blok pertama dalam urutan raster dari 4.096 blok.
    Ini sama dengan baris pertama 16 × 64 = 1.024 blok, bukan 32×32 blok.
    
    CATATAN PENTING: 1.024 blok = 32×32 blok (watermark 32×32) diambil dengan cara:
    flatten raster → ambil 1.024 pertama → reshape ke (32, 32).
    Jadi blok ke-k (urutan raster) → koefisien baris k//32, kolom k%32 pada output 32×32.

Dependencies:
    modules/dwt_haar.py, modules/dct_transform.py
    numpy

Kompatibilitas:
    * Input kanal: 2D ndarray, uint8 (R,G,B) atau float64 (Y,Cb,Cr).
    * Output selected_coefficients: (32,32) float64.
    * Output kanal rekonstruksi: float64, dimensi sama dengan input.
    * Tidak melakukan clipping atau konversi uint8 selama transformasi.
"""

from __future__ import annotations

import logging
import math
from time import perf_counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from modules.dwt_haar import (
    apply_haar_dwt,
    inverse_haar_dwt,
    validate_dwt_input,
)
from modules.dct_transform import (
    apply_dct_blocks,
    get_selected_coefficients,
    inverse_dct_blocks,
    replace_selected_coefficients,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Konstanta default
# ---------------------------------------------------------------------------
DEFAULT_WAVELET: str = "haar"
DEFAULT_LEVEL: int = 1
DEFAULT_MODE: str = "periodization"
DEFAULT_BLOCK_SIZE: int = 8
DEFAULT_COEFF_POSITION: Tuple[int, int] = (2, 3)
DEFAULT_WATERMARK_SHAPE: Tuple[int, int] = (32, 32)
BLOCK_SELECTION_STRATEGY: str = "raster"


# ===========================================================================
# Fungsi pembantu internal
# ===========================================================================

def _get_embedding_block_indices(
    grid_h: int,
    grid_w: int,
    n_embedding: int,
    strategy: str = BLOCK_SELECTION_STRATEGY,
) -> List[Tuple[int, int]]:
    """
    Menghasilkan daftar (gi, gj) untuk blok-blok embedding secara deterministik.

    Raster order: urutan kiri-ke-kanan, baris atas-ke-bawah.
        blok ke-0 → (0, 0)
        blok ke-1 → (0, 1)
        ...
        blok ke-(grid_w-1) → (0, grid_w-1)
        blok ke-grid_w → (1, 0)
        ...

    Args:
        grid_h     : jumlah baris blok.
        grid_w     : jumlah kolom blok.
        n_embedding: jumlah blok yang akan digunakan untuk embedding.
        strategy   : 'raster' (default dan satu-satunya yang didukung sekarang).

    Returns:
        List of (gi, gj) sepanjang n_embedding.

    Raises:
        ValueError: n_embedding > total blok tersedia atau strategi tidak dikenal.
    """
    total_blocks = grid_h * grid_w
    if n_embedding > total_blocks:
        raise ValueError(
            f"n_embedding ({n_embedding}) melebihi total blok tersedia "
            f"({total_blocks} = {grid_h}×{grid_w})."
        )
    if strategy != "raster":
        raise ValueError(
            f"Strategi '{strategy}' belum didukung. Gunakan 'raster'."
        )

    indices: List[Tuple[int, int]] = []
    for k in range(n_embedding):
        gi = k // grid_w
        gj = k % grid_w
        indices.append((gi, gj))
    return indices


def _validate_channel(channel: np.ndarray, context: str = "") -> None:
    """Validasi kanal 2D sebelum diproses."""
    prefix = f"[{context}] " if context else ""
    if not isinstance(channel, np.ndarray):
        raise TypeError(f"{prefix}Kanal harus np.ndarray, diterima {type(channel).__name__}.")
    if channel.ndim != 2:
        raise ValueError(
            f"{prefix}Kanal harus 2D (H, W), diterima shape {channel.shape}."
        )
    if channel.size == 0:
        raise ValueError(f"{prefix}Kanal tidak boleh kosong.")
    if channel.dtype.kind not in ("u", "i", "f"):
        raise TypeError(f"{prefix}Tipe data kanal tidak valid: {channel.dtype}.")
    if channel.dtype.kind == "f" and not np.isfinite(channel).all():
        raise ValueError(f"{prefix}Kanal mengandung NaN atau Inf.")


def _compute_reconstruction_metrics(
    original: np.ndarray,
    reconstructed: np.ndarray,
) -> Dict[str, float]:
    """
    Menghitung MSE, PSNR, dan maximum absolute error antara dua array.

    MSE   = mean( (original - reconstructed)² )
    PSNR  = 10 * log10( MAX² / MSE )   dengan MAX = max nilai data rentang
            (255 untuk uint8, atau max(|original|) jika float)
    max_abs_error = max( |original - reconstructed| )
    """
    orig_f = original.astype(np.float64)
    recon_f = reconstructed.astype(np.float64)
    diff = orig_f - recon_f

    mse = float(np.mean(diff ** 2))
    max_abs_err = float(np.max(np.abs(diff)))

    if mse == 0.0:
        psnr = float("inf")
    else:
        # Gunakan 255 sebagai referensi jika kanal uint8, else gunakan range aktual
        max_val = 255.0 if original.dtype == np.uint8 else float(np.max(np.abs(orig_f)))
        if max_val == 0.0:
            max_val = 1.0
        psnr = 10.0 * math.log10(max_val ** 2 / mse)

    return {
        "mse": mse,
        "psnr_db": psnr,
        "max_abs_error": max_abs_err,
    }


# ===========================================================================
# B. Persiapan Koefisien Embedding
# ===========================================================================

def prepare_embedding_coefficients(
    channel: np.ndarray,
    block_size: int = DEFAULT_BLOCK_SIZE,
    coeff_position: Tuple[int, int] = DEFAULT_COEFF_POSITION,
    watermark_shape: Tuple[int, int] = DEFAULT_WATERMARK_SHAPE,
    wavelet: str = DEFAULT_WAVELET,
    level: int = DEFAULT_LEVEL,
    mode: str = DEFAULT_MODE,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Mempersiapkan koefisien DCT untuk proses QIM embedding.

    Pipeline:
        kanal → Haar DWT → LL → DCT 8×8 → ambil 1.024 koefisien → reshape (32,32)

    Args:
        channel        : kanal 2D (H, W), uint8 atau float64.
        block_size     : ukuran blok DCT (default 8).
        coeff_position : posisi koefisien dalam blok (default (2,3)).
        watermark_shape: bentuk watermark = (wm_H, wm_W) (default (32,32)).
        wavelet        : wavelet DWT (default 'haar').
        level          : level DWT (default 1).
        mode           : boundary mode DWT (default 'periodization').

    Returns:
        (selected_coefficients, transform_context)

        selected_coefficients : ndarray (wm_H, wm_W) float64.
            Berisi 1.024 koefisien DCT dari 1.024 blok pertama (raster order).
            → dikirim ke package QIM untuk proses embedding.

        transform_context : dict berisi semua data yang diperlukan untuk rekonstruksi:
            'channel_original'    : kanal asli (float64 copy).
            'channel_shape'       : (H, W) kanal asli.
            'll'                  : sub-band LL float64.
            'lh'                  : sub-band LH float64.
            'hl'                  : sub-band HL float64.
            'hh'                  : sub-band HH float64.
            'dct_blocks'          : koefisien DCT seluruh blok (List[List[ndarray]]).
            'grid_shape'          : (grid_H, grid_W).
            'block_indices'       : list (gi,gj) blok embedding (1.024 indeks).
            'block_size'          : ukuran blok.
            'coeff_position'      : posisi koefisien.
            'watermark_shape'     : (wm_H, wm_W).
            'n_embedding'         : jumlah blok embedding.
            'wavelet'             : nama wavelet.
            'level'               : level DWT.
            'mode'                : boundary mode.
            'block_strategy'      : strategi pemilihan blok.
            'll_shape'            : shape sub-band LL.

        CATATAN: transform_context TIDAK diperlukan untuk extraction.
        Extraction hanya membutuhkan kanal dan konfigurasi parameter.

    Raises:
        TypeError / ValueError: input tidak valid.
    """
    _validate_channel(channel, "prepare_embedding_coefficients")

    channel_f64 = channel.astype(np.float64)
    h, w = channel_f64.shape

    # --- DWT ---
    t_dwt_start = perf_counter()
    ll, lh, hl, hh = apply_haar_dwt(channel_f64, level=level, wavelet=wavelet, mode=mode)
    t_dwt_end = perf_counter()

    # --- DCT blok ---
    t_dct_start = perf_counter()
    dct_blocks = apply_dct_blocks(ll, block_size=block_size)
    t_dct_end = perf_counter()

    grid_h = len(dct_blocks)
    grid_w = len(dct_blocks[0]) if grid_h > 0 else 0

    wm_h, wm_w = watermark_shape
    n_embedding = wm_h * wm_w  # 32 × 32 = 1.024

    # --- Blok embedding (raster order) ---
    block_indices = _get_embedding_block_indices(
        grid_h, grid_w, n_embedding, strategy=BLOCK_SELECTION_STRATEGY
    )

    # --- Ambil koefisien ---
    # Ambil koefisien dari SELURUH grid (grid_h, grid_w) = (64,64) = 4.096
    all_coefficients_grid = get_selected_coefficients(dct_blocks, position=coeff_position)

    # 1.024 koefisien embedding: ambil dari blok pertama n_embedding dalam raster order
    # all_coefficients_grid[gi, gj] untuk setiap (gi,gj) dalam block_indices
    embedding_coeff_flat = np.array(
        [all_coefficients_grid[gi, gj] for (gi, gj) in block_indices],
        dtype=np.float64,
    )
    selected_coefficients = embedding_coeff_flat.reshape(wm_h, wm_w)

    transform_context: Dict[str, Any] = {
        "channel_original": channel_f64.copy(),
        "channel_shape": (h, w),
        "ll": ll,
        "lh": lh,
        "hl": hl,
        "hh": hh,
        "dct_blocks": dct_blocks,
        "grid_shape": (grid_h, grid_w),
        "block_indices": block_indices,
        "block_size": block_size,
        "coeff_position": coeff_position,
        "watermark_shape": watermark_shape,
        "n_embedding": n_embedding,
        "wavelet": wavelet,
        "level": level,
        "mode": mode,
        "block_strategy": BLOCK_SELECTION_STRATEGY,
        "ll_shape": ll.shape,
        "time_dwt_seconds": t_dwt_end - t_dwt_start,
        "time_dct_seconds": t_dct_end - t_dct_start,
    }

    logger.debug(
        "prepare_embedding_coefficients: channel %s → LL %s → "
        "%d blok embedding → koefisien shape %s.",
        channel.shape, ll.shape, n_embedding, selected_coefficients.shape,
    )
    return selected_coefficients, transform_context


# ===========================================================================
# C. Rekonstruksi dari Koefisien yang Sudah Dimodifikasi QIM
# ===========================================================================

def reconstruct_from_embedding_coefficients(
    transform_context: Dict[str, Any],
    modified_coefficients: np.ndarray,
) -> np.ndarray:
    """
    Merekonstruksi kanal setelah koefisien dimodifikasi oleh QIM.

    Pipeline:
        modified_coefficients (32,32)
        → masukkan ke dct_blocks pada blok & posisi embedding
        → inverse DCT → LL_modified
        → inverse Haar DWT (dengan LH, HL, HH asli yang tidak berubah)
        → kanal hasil watermarking

    Args:
        transform_context    : dict dari prepare_embedding_coefficients.
        modified_coefficients: ndarray (32, 32) atau (1024,) float64.
            Hasil QIM embedding dari package anggota tim lain.
            Jumlah elemen HARUS 1.024.

    Returns:
        Kanal hasil rekonstruksi, ndarray float64, shape = channel_shape asli.
        TIDAK dilakukan clipping atau konversi uint8.

    Raises:
        ValueError: modified_coefficients memiliki jumlah elemen yang salah.
        KeyError  : transform_context tidak lengkap.
    """
    # Validasi modified_coefficients
    mod_coeff = np.asarray(modified_coefficients, dtype=np.float64)
    n_embedding = transform_context["n_embedding"]
    if mod_coeff.size != n_embedding:
        raise ValueError(
            f"modified_coefficients harus berisi {n_embedding} elemen, "
            f"diterima {mod_coeff.size}."
        )
    mod_coeff_flat = mod_coeff.ravel()

    # Ambil dari context
    dct_blocks = transform_context["dct_blocks"]
    block_indices = transform_context["block_indices"]
    coeff_position = transform_context["coeff_position"]
    lh = transform_context["lh"]
    hl = transform_context["hl"]
    hh = transform_context["hh"]
    channel_shape = transform_context["channel_shape"]
    wavelet = transform_context["wavelet"]
    level = transform_context["level"]
    mode = transform_context["mode"]

    # --- Ganti koefisien di blok embedding ---
    new_dct_blocks = replace_selected_coefficients(
        dct_blocks,
        modified_coefficients=mod_coeff_flat,
        block_indices=block_indices,
        position=coeff_position,
    )

    # --- Inverse DCT → LL_modified ---
    ll_modified = inverse_dct_blocks(new_dct_blocks)

    # --- Inverse Haar DWT ---
    # LH, HL, HH TIDAK diubah — hanya LL yang dimodifikasi
    coeffs = (ll_modified, lh, hl, hh)
    channel_reconstructed = inverse_haar_dwt(
        coefficients=coeffs,
        original_shape=channel_shape,
        wavelet=wavelet,
        mode=mode,
    )

    logger.debug(
        "reconstruct_from_embedding_coefficients: output shape %s.",
        channel_reconstructed.shape,
    )
    return channel_reconstructed


# ===========================================================================
# D. Extraction Koefisien (BLIND)
# ===========================================================================

def extract_dct_coefficients(
    channel: np.ndarray,
    block_size: int = DEFAULT_BLOCK_SIZE,
    coeff_position: Tuple[int, int] = DEFAULT_COEFF_POSITION,
    watermark_shape: Tuple[int, int] = DEFAULT_WATERMARK_SHAPE,
    wavelet: str = DEFAULT_WAVELET,
    level: int = DEFAULT_LEVEL,
    mode: str = DEFAULT_MODE,
) -> np.ndarray:
    """
    Mengekstraksi koefisien DCT dari kanal hasil watermarking secara BLIND.

    'Blind' berarti:
        * Tidak memerlukan citra host asli.
        * Tidak memerlukan transform_context dari proses embedding.
        * Tidak memerlukan koefisien DCT asli.
        * Tidak memerlukan watermark asli.
        Hanya memerlukan: kanal + parameter transformasi (konfigurasi).

    Pipeline identik dengan bagian embedding (hanya sampai pengambilan koefisien):
        kanal_watermarked (H, W)
        → Haar DWT level-1 → LL_w
        → DCT 8×8 pada LL_w → dct_blocks_w
        → ambil 1.024 blok pertama (raster order) → koefisien (32,32)
        → [QIM extraction oleh package lain]

    Dukungan serangan:
        * Gaussian Noise, Salt & Pepper, JPEG Compression, Median Filtering:
          diterima selama dimensi kanal masih sama (H, W).
        * Cropping / Rotation yang mengubah dimensi (H, W):
          TIDAK didukung secara otomatis — akan menghasilkan error jika dimensi
          tidak kompatibel dengan DWT + pembagian blok.

    Args:
        channel        : kanal watermarked 2D (H, W), uint8 atau float64.
        block_size     : ukuran blok DCT (default 8) — harus sama dengan embedding.
        coeff_position : posisi koefisien (default (2,3)) — harus sama dengan embedding.
        watermark_shape: (wm_H, wm_W) (default (32,32)) — menentukan n_embedding.
        wavelet        : wavelet (default 'haar') — harus sama.
        level          : level DWT (default 1) — harus sama.
        mode           : boundary mode (default 'periodization') — harus sama.

    Returns:
        ndarray (wm_H, wm_W) float64 — koefisien DCT dari kanal watermarked.
        → dikirim ke qim_extraction.py untuk decoding bit watermark.

    Raises:
        TypeError / ValueError: kanal tidak valid atau dimensi tidak kompatibel.
    """
    _validate_channel(channel, "extract_dct_coefficients")

    channel_f64 = channel.astype(np.float64)

    # --- DWT ---
    ll_w, _, _, _ = apply_haar_dwt(channel_f64, level=level, wavelet=wavelet, mode=mode)

    # --- DCT blok ---
    dct_blocks_w = apply_dct_blocks(ll_w, block_size=block_size)

    grid_h = len(dct_blocks_w)
    grid_w = len(dct_blocks_w[0]) if grid_h > 0 else 0

    wm_h, wm_w = watermark_shape
    n_embedding = wm_h * wm_w

    # --- Blok embedding (raster order — SAMA dengan embedding) ---
    block_indices = _get_embedding_block_indices(
        grid_h, grid_w, n_embedding, strategy=BLOCK_SELECTION_STRATEGY
    )

    # --- Ambil koefisien ---
    all_coeff_grid = get_selected_coefficients(dct_blocks_w, position=coeff_position)
    embedding_coeff_flat = np.array(
        [all_coeff_grid[gi, gj] for (gi, gj) in block_indices],
        dtype=np.float64,
    )
    extracted_coefficients = embedding_coeff_flat.reshape(wm_h, wm_w)

    logger.debug(
        "extract_dct_coefficients: channel %s → extracted shape %s.",
        channel.shape, extracted_coefficients.shape,
    )
    return extracted_coefficients


# ===========================================================================
# E. Validasi Roundtrip Transformasi
# ===========================================================================

def run_transform_roundtrip(
    channel: np.ndarray,
    block_size: int = DEFAULT_BLOCK_SIZE,
    wavelet: str = DEFAULT_WAVELET,
    level: int = DEFAULT_LEVEL,
    mode: str = DEFAULT_MODE,
) -> Dict[str, Any]:
    """
    Memvalidasi akurasi numerik pipeline DWT-DCT dengan roundtrip test.

    Test yang dilakukan:
        1. Haar DWT → inverse Haar DWT → bandingkan dengan asli.
        2. DCT blok → inverse DCT blok pada LL → bandingkan LL asli.
        3. Pipeline lengkap: DWT → DCT → IDCT → iDWT → bandingkan kanal asli.

    Args:
        channel   : kanal 2D (H, W).
        block_size: ukuran blok DCT.
        wavelet   : wavelet DWT.
        level     : level DWT.
        mode      : boundary mode.

    Returns:
        dict berisi:
            'dwt_roundtrip'   : {mse, psnr_db, max_abs_error} untuk DWT roundtrip.
            'dct_roundtrip'   : {mse, psnr_db, max_abs_error} untuk DCT roundtrip pada LL.
            'hybrid_roundtrip': {mse, psnr_db, max_abs_error} untuk pipeline lengkap.
            'channel_shape'   : shape kanal input.
            'll_shape'        : shape sub-band LL.
            'n_dct_blocks'    : jumlah blok DCT.
            'passes_dwt'      : bool, True jika MSE < 1e-20.
            'passes_dct'      : bool, True jika MSE < 1e-20.
            'passes_hybrid'   : bool, True jika MSE < 1e-20.
    """
    _validate_channel(channel, "run_transform_roundtrip")
    channel_f64 = channel.astype(np.float64)

    # --- Test 1: DWT roundtrip ---
    ll, lh, hl, hh = apply_haar_dwt(channel_f64, level=level, wavelet=wavelet, mode=mode)
    channel_dwt_recon = inverse_haar_dwt(
        (ll, lh, hl, hh), original_shape=channel_f64.shape, wavelet=wavelet, mode=mode
    )
    dwt_metrics = _compute_reconstruction_metrics(channel_f64, channel_dwt_recon)

    # --- Test 2: DCT roundtrip pada LL ---
    dct_blocks = apply_dct_blocks(ll, block_size=block_size)
    ll_recon = inverse_dct_blocks(dct_blocks)
    # Pastikan dimensi sama (LL dan ll_recon harus identik)
    min_h = min(ll.shape[0], ll_recon.shape[0])
    min_w = min(ll.shape[1], ll_recon.shape[1])
    dct_metrics = _compute_reconstruction_metrics(ll[:min_h, :min_w], ll_recon[:min_h, :min_w])

    # --- Test 3: Pipeline hybrid ---
    ll_modified = ll_recon  # tanpa modifikasi = roundtrip
    channel_hybrid_recon = inverse_haar_dwt(
        (ll_modified[:ll.shape[0], :ll.shape[1]], lh, hl, hh),
        original_shape=channel_f64.shape,
        wavelet=wavelet,
        mode=mode,
    )
    hybrid_metrics = _compute_reconstruction_metrics(channel_f64, channel_hybrid_recon)

    n_dct_blocks = len(dct_blocks) * (len(dct_blocks[0]) if dct_blocks else 0)

    return {
        "dwt_roundtrip": dwt_metrics,
        "dct_roundtrip": dct_metrics,
        "hybrid_roundtrip": hybrid_metrics,
        "channel_shape": channel_f64.shape,
        "ll_shape": ll.shape,
        "n_dct_blocks": n_dct_blocks,
        "passes_dwt": dwt_metrics["mse"] < 1e-20,
        "passes_dct": dct_metrics["mse"] < 1e-20,
        "passes_hybrid": hybrid_metrics["mse"] < 1e-20,
    }


# ===========================================================================
# F. Pengujian Penggantian Koefisien dengan Data Dummy
# ===========================================================================

def run_coefficient_replacement_test(
    channel: np.ndarray,
    dummy_coefficients: Optional[np.ndarray] = None,
    block_size: int = DEFAULT_BLOCK_SIZE,
    coeff_position: Tuple[int, int] = DEFAULT_COEFF_POSITION,
    watermark_shape: Tuple[int, int] = DEFAULT_WATERMARK_SHAPE,
    wavelet: str = DEFAULT_WAVELET,
    level: int = DEFAULT_LEVEL,
    mode: str = DEFAULT_MODE,
) -> Dict[str, Any]:
    """
    Menguji mekanisme penggantian koefisien menggunakan data dummy.

    PERINGATAN:
        Fungsi ini hanya untuk pengujian pipeline — BUKAN implementasi QIM.
        dummy_coefficients adalah data acak yang tidak mewakili hasil embedding watermark.
        Jangan menggunakan output fungsi ini sebagai kanal hasil watermarking yang sebenarnya.

    Proses:
        1. Siapkan transform context.
        2. Ambil koefisien embedding asli.
        3. Ganti koefisien dengan dummy_coefficients.
        4. Rekonstruksi kanal.
        5. Verifikasi bahwa hanya koefisien terpilih yang berubah.
        6. Hitung statistik rekonstruksi.

    Args:
        channel            : kanal 2D (H, W).
        dummy_coefficients : ndarray (32,32) atau None. Jika None, akan dibuat secara acak.
        (parameter lainnya): sama dengan fungsi lain.

    Returns:
        dict berisi:
            'original_coefficients'  : koefisien asli (32,32).
            'dummy_coefficients'     : koefisien dummy yang digunakan (32,32).
            'channel_reconstructed'  : kanal hasil rekonstruksi float64.
            'reconstruction_metrics' : {mse, psnr_db, max_abs_error}.
            'coeff_changed'          : bool, apakah koefisien embedding berubah.
            'non_embedding_unchanged': bool, apakah koefisien non-embedding tetap.
            'is_dummy_test'          : True (penanda bahwa ini adalah pengujian dummy).

    Raises:
        TypeError / ValueError: input tidak valid.
    """
    _validate_channel(channel, "run_coefficient_replacement_test")

    wm_h, wm_w = watermark_shape
    n_embedding = wm_h * wm_w

    # Siapkan transform context
    original_coefficients, transform_context = prepare_embedding_coefficients(
        channel,
        block_size=block_size,
        coeff_position=coeff_position,
        watermark_shape=watermark_shape,
        wavelet=wavelet,
        level=level,
        mode=mode,
    )

    # Buat dummy_coefficients jika tidak diberikan
    if dummy_coefficients is None:
        rng = np.random.default_rng(seed=42)
        dummy_coefficients = rng.uniform(
            low=float(original_coefficients.min()),
            high=float(original_coefficients.max()),
            size=(wm_h, wm_w),
        ).astype(np.float64)
        logger.info(
            "run_coefficient_replacement_test: dummy_coefficients dibuat secara acak "
            "(seed=42). INI BUKAN HASIL QIM."
        )

    dummy_coeff = np.asarray(dummy_coefficients, dtype=np.float64)
    if dummy_coeff.size != n_embedding:
        raise ValueError(
            f"dummy_coefficients harus berisi {n_embedding} elemen, "
            f"diterima {dummy_coeff.size}."
        )

    # Rekonstruksi dengan koefisien dummy
    channel_reconstructed = reconstruct_from_embedding_coefficients(
        transform_context, dummy_coeff
    )

    # Verifikasi penggantian: ekstrak koefisien dari kanal hasil rekonstruksi
    extracted_after = extract_dct_coefficients(
        channel_reconstructed,
        block_size=block_size,
        coeff_position=coeff_position,
        watermark_shape=watermark_shape,
        wavelet=wavelet,
        level=level,
        mode=mode,
    )

    # Hitung metrik rekonstruksi
    channel_f64 = channel.astype(np.float64)
    metrics = _compute_reconstruction_metrics(channel_f64, channel_reconstructed)

    # Verifikasi: koefisien embedding berubah
    coeff_changed = not np.allclose(
        original_coefficients, dummy_coeff.reshape(wm_h, wm_w)
    )

    # Verifikasi: koefisien non-embedding pada blok embedding tidak berubah
    # (koefisien posisi lain dalam blok yang sama harus identik)
    block_indices = transform_context["block_indices"]
    dct_original = transform_context["dct_blocks"]

    # Re-compute DCT dari kanal rekonstruksi untuk perbandingan
    ll_recon, _, _, _ = apply_haar_dwt(
        channel_reconstructed, level=level, wavelet=wavelet, mode=mode
    )
    dct_recon = apply_dct_blocks(ll_recon, block_size=block_size)

    row, col = coeff_position
    non_emb_unchanged = True
    for gi, gj in block_indices[:5]:  # periksa 5 blok pertama sebagai sampel
        orig_block = dct_original[gi][gj].copy()
        recon_block = dct_recon[gi][gj]
        # Koefisien posisi lain seharusnya sangat dekat (ada error numerik kecil)
        orig_block[row, col] = recon_block[row, col]  # abaikan koefisien yang sengaja diubah
        if not np.allclose(orig_block, recon_block, atol=1e-8):
            non_emb_unchanged = False
            break

    return {
        "original_coefficients": original_coefficients,
        "dummy_coefficients": dummy_coeff.reshape(wm_h, wm_w),
        "extracted_after_replacement": extracted_after,
        "channel_reconstructed": channel_reconstructed,
        "reconstruction_metrics": metrics,
        "coeff_changed": coeff_changed,
        "non_embedding_unchanged": non_emb_unchanged,
        "is_dummy_test": True,  # penanda eksplisit bahwa ini bukan QIM nyata
    }
