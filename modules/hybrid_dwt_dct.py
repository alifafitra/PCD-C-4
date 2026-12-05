"""Pipeline transformasi Hybrid DWT-DCT untuk persiapan embedding, rekonstruksi, dan ekstraksi blind."""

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

# Konfigurasi Default
DEFAULT_WAVELET: str = "haar"
DEFAULT_LEVEL: int = 1
DEFAULT_MODE: str = "periodization"
DEFAULT_BLOCK_SIZE: int = 8
DEFAULT_COEFF_POSITION: Tuple[int, int] = (2, 3)
DEFAULT_WATERMARK_SHAPE: Tuple[int, int] = (32, 32)
BLOCK_SELECTION_STRATEGY: str = "raster"


# Utilitas Internal
def _get_embedding_block_indices(
    grid_h: int,
    grid_w: int,
    n_embedding: int,
    strategy: str = BLOCK_SELECTION_STRATEGY,
) -> List[Tuple[int, int]]:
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
    orig_f = original.astype(np.float64)
    recon_f = reconstructed.astype(np.float64)
    diff = orig_f - recon_f

    mse = float(np.mean(diff ** 2))
    max_abs_err = float(np.max(np.abs(diff)))

    if mse == 0.0:
        psnr = float("inf")
    else:
        max_val = 255.0 if original.dtype == np.uint8 else float(np.max(np.abs(orig_f)))
        if max_val == 0.0:
            max_val = 1.0
        psnr = 10.0 * math.log10(max_val ** 2 / mse)

    return {
        "mse": mse,
        "psnr_db": psnr,
        "max_abs_error": max_abs_err,
    }


# Persiapan Koefisien Embedding
def prepare_embedding_coefficients(
    channel: np.ndarray,
    block_size: int = DEFAULT_BLOCK_SIZE,
    coeff_position: Tuple[int, int] = DEFAULT_COEFF_POSITION,
    watermark_shape: Tuple[int, int] = DEFAULT_WATERMARK_SHAPE,
    wavelet: str = DEFAULT_WAVELET,
    level: int = DEFAULT_LEVEL,
    mode: str = DEFAULT_MODE,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Menyiapkan koefisien DCT terpilih dan transform_context untuk proses embedding."""
    _validate_channel(channel, "prepare_embedding_coefficients")

    channel_f64 = channel.astype(np.float64)
    h, w = channel_f64.shape

    t_dwt_start = perf_counter()
    ll, lh, hl, hh = apply_haar_dwt(channel_f64, level=level, wavelet=wavelet, mode=mode)
    t_dwt_end = perf_counter()

    t_dct_start = perf_counter()
    dct_blocks = apply_dct_blocks(ll, block_size=block_size)
    t_dct_end = perf_counter()

    grid_h = len(dct_blocks)
    grid_w = len(dct_blocks[0]) if grid_h > 0 else 0

    wm_h, wm_w = watermark_shape
    n_embedding = wm_h * wm_w

    block_indices = _get_embedding_block_indices(
        grid_h, grid_w, n_embedding, strategy=BLOCK_SELECTION_STRATEGY
    )

    all_coefficients_grid = get_selected_coefficients(dct_blocks, position=coeff_position)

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


# Rekonstruksi Kanal
def reconstruct_from_embedding_coefficients(
    transform_context: Dict[str, Any],
    modified_coefficients: np.ndarray,
) -> np.ndarray:
    """Merekonstruksi kanal float64 dari koefisien DCT yang telah dimodifikasi."""
    mod_coeff = np.asarray(modified_coefficients, dtype=np.float64)
    n_embedding = transform_context["n_embedding"]
    if mod_coeff.size != n_embedding:
        raise ValueError(
            f"modified_coefficients harus berisi {n_embedding} elemen, "
            f"diterima {mod_coeff.size}."
        )
    mod_coeff_flat = mod_coeff.ravel()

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

    new_dct_blocks = replace_selected_coefficients(
        dct_blocks,
        modified_coefficients=mod_coeff_flat,
        block_indices=block_indices,
        position=coeff_position,
    )

    ll_modified = inverse_dct_blocks(new_dct_blocks)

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


# Extraction Koefisien (Blind)
def extract_dct_coefficients(
    channel: np.ndarray,
    block_size: int = DEFAULT_BLOCK_SIZE,
    coeff_position: Tuple[int, int] = DEFAULT_COEFF_POSITION,
    watermark_shape: Tuple[int, int] = DEFAULT_WATERMARK_SHAPE,
    wavelet: str = DEFAULT_WAVELET,
    level: int = DEFAULT_LEVEL,
    mode: str = DEFAULT_MODE,
) -> np.ndarray:
    """Mengekstraksi koefisien DCT terpilih secara blind dari kanal watermarked."""
    _validate_channel(channel, "extract_dct_coefficients")

    channel_f64 = channel.astype(np.float64)

    ll_w, _, _, _ = apply_haar_dwt(channel_f64, level=level, wavelet=wavelet, mode=mode)

    dct_blocks_w = apply_dct_blocks(ll_w, block_size=block_size)

    grid_h = len(dct_blocks_w)
    grid_w = len(dct_blocks_w[0]) if grid_h > 0 else 0

    wm_h, wm_w = watermark_shape
    n_embedding = wm_h * wm_w

    block_indices = _get_embedding_block_indices(
        grid_h, grid_w, n_embedding, strategy=BLOCK_SELECTION_STRATEGY
    )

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


# Validasi Roundtrip
def run_transform_roundtrip(
    channel: np.ndarray,
    block_size: int = DEFAULT_BLOCK_SIZE,
    wavelet: str = DEFAULT_WAVELET,
    level: int = DEFAULT_LEVEL,
    mode: str = DEFAULT_MODE,
) -> Dict[str, Any]:
    """Menguji akurasi numerik roundtrip DWT, DCT, dan pipeline hybrid."""
    _validate_channel(channel, "run_transform_roundtrip")
    channel_f64 = channel.astype(np.float64)

    ll, lh, hl, hh = apply_haar_dwt(channel_f64, level=level, wavelet=wavelet, mode=mode)
    channel_dwt_recon = inverse_haar_dwt(
        (ll, lh, hl, hh), original_shape=channel_f64.shape, wavelet=wavelet, mode=mode
    )
    dwt_metrics = _compute_reconstruction_metrics(channel_f64, channel_dwt_recon)

    dct_blocks = apply_dct_blocks(ll, block_size=block_size)
    ll_recon = inverse_dct_blocks(dct_blocks)
    min_h = min(ll.shape[0], ll_recon.shape[0])
    min_w = min(ll.shape[1], ll_recon.shape[1])
    dct_metrics = _compute_reconstruction_metrics(ll[:min_h, :min_w], ll_recon[:min_h, :min_w])

    ll_modified = ll_recon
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


# Pengujian Penggantian Koefisien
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
    """Menguji mekanisme penggantian koefisien dan rekonstruksi menggunakan data dummy."""
    _validate_channel(channel, "run_coefficient_replacement_test")

    wm_h, wm_w = watermark_shape
    n_embedding = wm_h * wm_w

    original_coefficients, transform_context = prepare_embedding_coefficients(
        channel,
        block_size=block_size,
        coeff_position=coeff_position,
        watermark_shape=watermark_shape,
        wavelet=wavelet,
        level=level,
        mode=mode,
    )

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

    channel_reconstructed = reconstruct_from_embedding_coefficients(
        transform_context, dummy_coeff
    )

    extracted_after = extract_dct_coefficients(
        channel_reconstructed,
        block_size=block_size,
        coeff_position=coeff_position,
        watermark_shape=watermark_shape,
        wavelet=wavelet,
        level=level,
        mode=mode,
    )

    channel_f64 = channel.astype(np.float64)
    metrics = _compute_reconstruction_metrics(channel_f64, channel_reconstructed)

    coeff_changed = not np.allclose(
        original_coefficients, dummy_coeff.reshape(wm_h, wm_w)
    )

    block_indices = transform_context["block_indices"]
    dct_original = transform_context["dct_blocks"]

    ll_recon, _, _, _ = apply_haar_dwt(
        channel_reconstructed, level=level, wavelet=wavelet, mode=mode
    )
    dct_recon = apply_dct_blocks(ll_recon, block_size=block_size)

    row, col = coeff_position
    non_emb_unchanged = True
    for gi, gj in block_indices[:5]:
        orig_block = dct_original[gi][gj].copy()
        recon_block = dct_recon[gi][gj]
        orig_block[row, col] = recon_block[row, col]  # Abaikan posisi yang memang dimodifikasi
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
        "is_dummy_test": True,
    }
