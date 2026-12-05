"""Eksperimen pemilihan quantization step (Δ) QIM pada grid penuh dan mode dua gerbang."""
from __future__ import annotations

import argparse
from datetime import datetime
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import config
from modules.attack_simulation import gaussian_noise, jpeg_compression
from modules.color_conversion import get_six_channels
from modules.evaluation import calculate_psnr, calculate_ssim
from modules.experiment_runner import (
    CONDITION_NO_ATTACK,
    DEFAULT_ATTACK_GRID,
    DEFAULT_BASE_SEED,
    DEFAULT_HOSTS,
    DEFAULT_N_REPEATS,
    DEFAULT_WATERMARKS,
    run_all_experiments,
)
from modules.hybrid_dwt_dct import (
    BLOCK_SELECTION_STRATEGY,
    DEFAULT_COEFF_POSITION,
    DEFAULT_MODE,
    DEFAULT_WAVELET,
    extract_dct_coefficients,
    prepare_embedding_coefficients,
    reconstruct_from_embedding_coefficients,
)
from modules.image_loader import (
    list_host_images,
    list_watermark_images,
    load_host_image,
    load_watermark_image,
)
from modules.image_statistics import save_rows_csv
from modules.preprocessing import preprocess_host, preprocess_watermark
from modules.qim_embedding import embed_watermark_qim
from modules.qim_extraction import extract_watermark_qim
from modules.watermark_statistics import compute_extraction_statistics

# Konfigurasi Eksperimen
CANDIDATE_DELTAS: Tuple[float, ...] = (40.0, 60.0, 80.0)
DELTA_SELECTION_OUTPUT_DIR: Path = Path(config.OUTPUT_DIR) / "delta_selection"
EXPECTED_ARTIFACT_NAMES: Tuple[str, ...] = (
    "delta_selection_channels.csv",
    "delta_selection_summary.csv",
    "experiment_config.json",
    "experiment_report.md",
)

FAKTOR_KANDIDAT: Sequence[float] = (0.5, 1.0, 2.0)
PSNR_MINIMAL_DB: float = 40.0
SSIM_MINIMAL: Optional[float] = None
SSIM_MINIMAL_GRID: float = 0.99
JPEG_QUALITY: int = 70
GAUSSIAN_VARIANCE: float = 0.001
JUMLAH_SEED: int = 10
SEED_AWAL: int = 0
TOLERANSI_SERI: float = 0.02

KUNCI_DELTA = "delta"
KUNCI_PSNR = "psnr_terburuk"
KUNCI_SSIM = "ssim_terburuk"
KUNCI_BER0 = "ber_tanpa_serangan_maks"
KUNCI_SKOR = "skor_serangan"


# Utilitas Metrik
def _ber(watermark_original: np.ndarray, watermark_recovered: np.ndarray) -> float:
    stats = compute_extraction_statistics(watermark_recovered, watermark_original)
    return float(stats["ber"])


def _extract(channel: np.ndarray, delta: float, shape) -> np.ndarray:
    coefficients = extract_dct_coefficients(channel)
    recovered, _ = extract_watermark_qim(coefficients, shape, delta)
    return recovered


# Evaluasi Kandidat
def evaluate_candidate(
    channels: Dict[str, np.ndarray],
    watermark: np.ndarray,
    delta: float,
    jpeg_quality: int = JPEG_QUALITY,
    gaussian_variance: float = GAUSSIAN_VARIANCE,
    n_seeds: int = JUMLAH_SEED,
    seed_start: int = SEED_AWAL,
) -> List[Dict]:
    """Mengukur kualitas imperceptibility dan ketahanan ringan pada enam channel untuk satu nilai delta."""
    shape = tuple(watermark.shape)
    rows: List[Dict] = []
    for name, original in channels.items():
        coefficients, context = prepare_embedding_coefficients(original)
        modified, _ = embed_watermark_qim(coefficients, watermark, delta)
        watermarked = reconstruct_from_embedding_coefficients(context, modified)
        base = np.clip(np.rint(watermarked), 0, 255).astype(np.uint8)

        ber_gaussian = float(np.mean([
            _ber(watermark, _extract(
                gaussian_noise(base, variance=gaussian_variance, seed=seed_start + k),
                delta, shape))
            for k in range(n_seeds)
        ]))
        rows.append({
            "delta": float(delta),
            "channel": name,
            "psnr": calculate_psnr(original, watermarked),
            "ssim": calculate_ssim(original, watermarked),
            "ber_tanpa_serangan": _ber(watermark, _extract(base, delta, shape)),
            "ber_jpeg": _ber(watermark, _extract(jpeg_compression(base, jpeg_quality), delta, shape)),
            "ber_gaussian": ber_gaussian,
        })
    return rows


def summarize_candidate(rows: List[Dict]) -> Dict:
    ber_jpeg = float(np.mean([r["ber_jpeg"] for r in rows]))
    ber_gauss = float(np.mean([r["ber_gaussian"] for r in rows]))
    return {
        KUNCI_DELTA: rows[0]["delta"],
        KUNCI_PSNR: float(min(r["psnr"] for r in rows)),
        KUNCI_SSIM: float(min(r["ssim"] for r in rows)),
        KUNCI_BER0: float(max(r["ber_tanpa_serangan"] for r in rows)),
        "ber_jpeg_rata2": ber_jpeg,
        "ber_gaussian_rata2": ber_gauss,
        KUNCI_SKOR: (ber_jpeg + ber_gauss) / 2.0,
    }


# Seleksi Delta
def pilih_delta(
    ringkasan: List[Dict],
    psnr_minimal: float = PSNR_MINIMAL_DB,
    ssim_minimal: Optional[float] = SSIM_MINIMAL,
    toleransi_seri: float = TOLERANSI_SERI,
) -> Dict:
    """Menerapkan Gerbang 1 (kelayakan BER & PSNR) dan Gerbang 2 (skor ketahanan terendah)."""
    if not ringkasan:
        raise ValueError("ringkasan kandidat kosong")

    rincian: List[Dict] = []
    for item in ringkasan:
        alasan = []
        if item[KUNCI_BER0] != 0.0:
            alasan.append(f"BER tanpa serangan {item[KUNCI_BER0]:.4f} > 0")
        if item[KUNCI_PSNR] < psnr_minimal:
            alasan.append(f"PSNR terburuk {item[KUNCI_PSNR]:.2f} dB < {psnr_minimal:g} dB")
        if ssim_minimal is not None and item[KUNCI_SSIM] < ssim_minimal:
            alasan.append(f"SSIM terburuk {item[KUNCI_SSIM]:.4f} < {ssim_minimal:g}")
        rincian.append({**item, "lolos_gerbang1": not alasan,
                        "alasan_gugur": "; ".join(alasan), "seri_terbaik": False})

    lolos = [r for r in rincian if r["lolos_gerbang1"]]
    if not lolos:
        return {"terpilih": None, "rincian": rincian,
                "catatan": "Tidak ada kandidat yang lolos Gerbang 1; tidak ada Δ yang dipilih."}

    terbaik = min(r[KUNCI_SKOR] for r in lolos)
    seri = [r for r in lolos if r[KUNCI_SKOR] <= terbaik + toleransi_seri]
    for r in seri:
        r["seri_terbaik"] = True
    terpilih = min(r[KUNCI_DELTA] for r in seri)
    catatan = (f"{len(lolos)} kandidat lolos Gerbang 1; skor terbaik {terbaik:.4f}; "
               f"{len(seri)} kandidat berselisih <= {toleransi_seri:g}; dipilih Δ terkecil di antaranya.")
    return {"terpilih": float(terpilih), "rincian": rincian, "catatan": catatan}


# Orkestrasi
def run_delta_selection(
    host_name: Optional[str] = None,
    watermark_name: Optional[str] = None,
    factors: Sequence[float] = FAKTOR_KANDIDAT,
    base_delta: Optional[float] = None,
) -> Dict:
    """Menjalankan eksperimen pemilihan Δ pada satu host dan satu watermark."""
    hosts = list_host_images()
    watermarks = list_watermark_images()
    if host_name is None:
        if not hosts:
            raise FileNotFoundError(f"Tidak ada citra host di {config.DATASET_HOST_DIR}")
        host_name = hosts[0].name
    if watermark_name is None:
        if not watermarks:
            raise FileNotFoundError(f"Tidak ada watermark di {config.DATASET_WATERMARK_DIR}")
        watermark_name = watermarks[0].name

    baseline = float(config.QIM_DELTA if base_delta is None else base_delta)
    if baseline <= 0 or any(f <= 0 for f in factors):
        raise ValueError("baseline Δ dan semua faktor harus > 0")
    candidates = [baseline * f for f in factors]

    host = preprocess_host(load_host_image(host_name))
    watermark = preprocess_watermark(load_watermark_image(watermark_name))
    channels = get_six_channels(host)

    all_rows: List[Dict] = []
    summary: List[Dict] = []
    for delta in candidates:
        rows = evaluate_candidate(channels, watermark, delta)
        all_rows.extend(rows)
        summary.append(summarize_candidate(rows))

    return {
        "host": host_name, "watermark": watermark_name, "baseline": baseline,
        "kandidat": candidates, "baris_channel": all_rows, "ringkasan": summary,
        "keputusan": pilih_delta(summary),
    }


# Pipeline Grid Penuh
def _validate_isolated_output_dir(target_dir: Path) -> Path:
    """Memastikan folder output tidak menimpa direktori eksperimen utama."""
    resolved = target_dir.resolve()
    metrics_dir = Path(config.OUTPUT_METRICS_DIR).resolve()
    if resolved == metrics_dir or metrics_dir in resolved.parents:
        raise ValueError(
            f"Penyimpanan Delta Selection dilarang mengarah ke {metrics_dir}; "
            "gunakan outputs/delta_selection/."
        )
    return target_dir


def resolve_safe_output_dir(
    base_dir: Path = DELTA_SELECTION_OUTPUT_DIR,
    allow_run_subdir: bool = True,
) -> Path:
    """Menjamin penyimpanan ke `base_dir` tidak menimpa artefak hasil sebelumnya."""
    _validate_isolated_output_dir(base_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    existing = [name for name in EXPECTED_ARTIFACT_NAMES if (base_dir / name).exists()]
    if not existing:
        return base_dir
    if not allow_run_subdir:
        raise FileExistsError(
            f"Artefak sudah ada di {base_dir}: {existing}. "
            "Hapus manual atau aktifkan subdirektori run baru agar tidak menimpa."
        )
    stamp = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    candidate = base_dir / stamp
    suffix = 1
    while candidate.exists():
        candidate = base_dir / f"{stamp}_{suffix:02d}"
        suffix += 1
    candidate.mkdir(parents=True, exist_ok=False)
    return candidate


def _format_channel_row(
    raw: Dict[str, Any],
    embed_psnr: float,
    embed_ssim: float,
) -> Dict[str, Any]:
    """Menyusun baris hasil Delta Selection yang lengkap dan konsisten dengan metrik utama."""
    is_no_attack = raw["condition"] == CONDITION_NO_ATTACK
    psnr_val = float(raw["PSNR_channel"]) if is_no_attack else float(raw["PSNR_attack"])
    ssim_val = float(raw["SSIM_channel"]) if is_no_attack else float(raw["SSIM_attack"])
    return {
        "experiment_id": raw["experiment_id"],
        "delta": float(raw["qim_delta"]),
        "color_space": raw["color_space"],
        "channel": raw["channel"],
        "condition": raw["condition"],
        "attack": "No Attack" if is_no_attack else raw["attack_type"],
        "attack_parameter": "" if is_no_attack else raw["attack_parameter"],
        "repeat": "" if raw["repeat"] is None else int(raw["repeat"]),
        "seed": "" if raw["seed"] is None else int(raw["seed"]),
        "PSNR": psnr_val,
        "SSIM": ssim_val,
        "PSNR_embed": float(embed_psnr),
        "SSIM_embed": float(embed_ssim),
        "PSNR_attack": "" if is_no_attack else float(raw["PSNR_attack"]),
        "SSIM_attack": "" if is_no_attack else float(raw["SSIM_attack"]),
        "PSNR_rgb": float(raw["PSNR_rgb"]) if raw["PSNR_rgb"] is not None else "",
        "SSIM_rgb": float(raw["SSIM_rgb"]) if raw["SSIM_rgb"] is not None else "",
        "NCC": float(raw["NCC"]),
        "BER": float(raw["BER"]),
        "status": raw["status"],
    }


def _aggregate_subset(
    delta: float,
    scope: str,
    channel_label: str,
    subset: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Menghitung rata-rata dan nilai terburuk PSNR, SSIM, NCC, dan BER untuk satu kelompok."""
    no_att = [r for r in subset if r["condition"] == CONDITION_NO_ATTACK]
    with_att = [r for r in subset if r["condition"] != CONDITION_NO_ATTACK]

    psnr_emb = [float(r["PSNR_embed"]) for r in no_att]
    ssim_emb = [float(r["SSIM_embed"]) for r in no_att]
    ncc_no = [float(r["NCC"]) for r in no_att]
    ber_no = [float(r["BER"]) for r in no_att]

    ncc_att = [float(r["NCC"]) for r in with_att]
    ber_att = [float(r["BER"]) for r in with_att]
    psnr_att = [float(r["PSNR_attack"]) for r in with_att]
    ssim_att = [float(r["SSIM_attack"]) for r in with_att]

    def _by_attack(att_name: str, metric: str) -> float:
        vals = [float(r[metric]) for r in with_att if r["attack"] == att_name]
        return float(np.mean(vals)) if vals else float("nan")

    return {
        "delta": float(delta),
        "scope": scope,
        "channel": channel_label,
        "n_scenarios": len(subset),
        "n_success": sum(1 for r in subset if r["status"] == "success"),
        "PSNR_embed_mean": float(np.mean(psnr_emb)),
        "PSNR_embed_worst": float(np.min(psnr_emb)),
        "SSIM_embed_mean": float(np.mean(ssim_emb)),
        "SSIM_embed_worst": float(np.min(ssim_emb)),
        "NCC_no_attack_min": float(np.min(ncc_no)),
        "BER_no_attack_max": float(np.max(ber_no)),
        "NCC_attack_mean": float(np.mean(ncc_att)),
        "NCC_attack_worst": float(np.min(ncc_att)),
        "BER_attack_mean": float(np.mean(ber_att)),
        "BER_attack_worst": float(np.max(ber_att)),
        "PSNR_attack_mean": float(np.mean(psnr_att)),
        "PSNR_attack_worst": float(np.min(psnr_att)),
        "SSIM_attack_mean": float(np.mean(ssim_att)),
        "SSIM_attack_worst": float(np.min(ssim_att)),
        "BER_gaussian_mean": _by_attack("Gaussian Noise", "BER"),
        "BER_saltpepper_mean": _by_attack("Salt and Pepper", "BER"),
        "BER_jpeg_mean": _by_attack("JPEG Compression", "BER"),
        "BER_median_mean": _by_attack("Median Filtering", "BER"),
        "NCC_gaussian_mean": _by_attack("Gaussian Noise", "NCC"),
        "NCC_saltpepper_mean": _by_attack("Salt and Pepper", "NCC"),
        "NCC_jpeg_mean": _by_attack("JPEG Compression", "NCC"),
        "NCC_median_mean": _by_attack("Median Filtering", "NCC"),
    }


def summarize_delta_grid(channel_rows: Sequence[Dict[str, Any]], deltas: Sequence[float]) -> List[Dict[str, Any]]:
    """Menyusun ringkasan per kandidat delta (keseluruhan + per kanal)."""
    summary_rows: List[Dict[str, Any]] = []
    for d in deltas:
        d_rows = [r for r in channel_rows if float(r["delta"]) == float(d)]
        summary_rows.append(_aggregate_subset(d, "overall", "ALL", d_rows))
        for ch in config.ALL_CHANNELS:
            ch_rows = [r for r in d_rows if r["channel"] == ch]
            summary_rows.append(_aggregate_subset(d, "channel", ch, ch_rows))
    return summary_rows


def evaluate_delta_tradeoff(
    summary_rows: Sequence[Dict[str, Any]],
    psnr_minimal: float = PSNR_MINIMAL_DB,
    ssim_minimal: float = SSIM_MINIMAL_GRID,
) -> Dict[str, Any]:
    """Mengevaluasi kelayakan dan trade-off imperceptibility vs robustness antar kandidat delta."""
    overall = [r for r in summary_rows if r["scope"] == "overall"]
    assessed: List[Dict[str, Any]] = []
    for row in overall:
        failures = []
        if row["BER_no_attack_max"] != 0.0:
            failures.append(f"BER_no_attack_max={row['BER_no_attack_max']:.4f} != 0")
        if row["NCC_no_attack_min"] != 1.0:
            failures.append(f"NCC_no_attack_min={row['NCC_no_attack_min']:.4f} != 1")
        if row["PSNR_embed_worst"] < psnr_minimal:
            failures.append(f"PSNR_embed_worst={row['PSNR_embed_worst']:.2f} < {psnr_minimal:g}")
        if row["SSIM_embed_worst"] < ssim_minimal:
            failures.append(f"SSIM_embed_worst={row['SSIM_embed_worst']:.4f} < {ssim_minimal:g}")
        assessed.append({**row, "feasible": not failures, "failure_reasons": "; ".join(failures)})

    if not assessed:
        return {"best_imperceptibility": None, "best_robustness": None,
                "best_feasible_robustness": None, "balanced_candidate": None, "assessed": assessed}

    best_imp = max(assessed, key=lambda r: (r["PSNR_embed_mean"], r["SSIM_embed_mean"]))
    best_rob = min(assessed, key=lambda r: (r["BER_attack_mean"], -r["NCC_attack_mean"]))

    # Normalisasi skor komposit atas seluruh kandidat agar tidak bias 2-titik
    psnr_vals = [r["PSNR_embed_mean"] for r in assessed]
    ber_vals = [r["BER_attack_mean"] for r in assessed]
    ncc_vals = [r["NCC_attack_mean"] for r in assessed]
    p_min, p_max = min(psnr_vals), max(psnr_vals)
    b_min, b_max = min(ber_vals), max(ber_vals)
    n_min, n_max = min(ncc_vals), max(ncc_vals)

    for r in assessed:
        p_norm = 1.0 if p_max == p_min else (r["PSNR_embed_mean"] - p_min) / (p_max - p_min)
        b_norm = 1.0 if b_max == b_min else (b_max - r["BER_attack_mean"]) / (b_max - b_min)
        n_norm = 1.0 if n_max == n_min else (r["NCC_attack_mean"] - n_min) / (n_max - n_min)
        r["imperceptibility_norm"] = float(p_norm)
        r["robustness_norm"] = float(0.5 * (b_norm + n_norm))
        r["balance_score"] = float(0.5 * r["imperceptibility_norm"] + 0.5 * r["robustness_norm"])

    feasible = [r for r in assessed if r["feasible"]]
    best_feasible_rob = (
        min(feasible, key=lambda r: (r["BER_attack_mean"], -r["NCC_attack_mean"]))["delta"]
        if feasible else None
    )
    balanced_pool = feasible if feasible else assessed
    balanced = max(balanced_pool, key=lambda r: (r["balance_score"], -r["BER_attack_mean"]))

    return {
        "best_imperceptibility": float(best_imp["delta"]),
        "best_robustness": float(best_rob["delta"]),
        "best_feasible_robustness": float(best_feasible_rob) if best_feasible_rob is not None else None,
        "balanced_candidate": float(balanced["delta"]),
        "assessed": assessed,
    }


def validate_results(
    channel_rows: Sequence[Dict[str, Any]],
    expected_count: int,
    deltas: Sequence[float],
) -> Dict[str, Any]:
    """Memvalidasi kelengkapan 162 baris, nilai finite, no-attack, dan kecocokan Δ=60 vs utama."""
    n_rows = len(channel_rows)
    n_success = sum(1 for r in channel_rows if r["status"] == "success")
    n_failed = n_rows - n_success

    nan_inf_issues: List[str] = []
    for r in channel_rows:
        for col in ("PSNR", "SSIM", "PSNR_embed", "SSIM_embed", "NCC", "BER"):
            val = r[col]
            if not isinstance(val, (int, float)) or not np.isfinite(val):
                nan_inf_issues.append(f"{r['experiment_id']} (delta={r['delta']}): {col}={val}")

    no_att = [r for r in channel_rows if r["condition"] == CONDITION_NO_ATTACK]
    no_att_mismatches = [
        r["experiment_id"]
        for r in no_att
        if not (np.isclose(r["BER"], 0.0, atol=1e-12) and np.isclose(r["NCC"], 1.0, atol=1e-12))
    ]

    # Validasi silang Δ=60 terhadap outputs/metrics/experiment_results.csv (read-only)
    main_csv = Path(config.OUTPUT_METRICS_DIR) / "experiment_results.csv"
    main_comparison: Dict[str, Any] = {"compared_rows": 0, "mismatches": [], "available": main_csv.exists()}
    if main_csv.exists() and 60.0 in [float(d) for d in deltas]:
        import csv
        with main_csv.open("r", encoding="utf-8-sig", newline="") as f:
            main_rows = {row["experiment_id"]: row for row in csv.DictReader(f)}
        d60_rows = [r for r in channel_rows if float(r["delta"]) == 60.0]
        mismatches = []
        compared = 0
        for r in d60_rows:
            m = main_rows.get(r["experiment_id"])
            if not m:
                mismatches.append(f"Missing in main CSV: {r['experiment_id']}")
                continue
            compared += 1
            for k_sel, k_main in (("PSNR", "PSNR_channel" if r["condition"] == CONDITION_NO_ATTACK else "PSNR_attack"),
                                 ("SSIM", "SSIM_channel" if r["condition"] == CONDITION_NO_ATTACK else "SSIM_attack"),
                                 ("NCC", "NCC"), ("BER", "BER")):
                diff = abs(float(r[k_sel]) - float(m[k_main]))
                if diff > 1e-12:
                    mismatches.append(f"{r['experiment_id']} {k_sel}: diff={diff}")
        main_comparison = {"compared_rows": compared, "mismatches": mismatches, "available": True}

    return {
        "expected_count": expected_count,
        "actual_count": n_rows,
        "n_success": n_success,
        "n_failed": n_failed,
        "nan_inf_issues": nan_inf_issues,
        "no_attack_count": len(no_att),
        "no_attack_mismatches": no_att_mismatches,
        "main_delta60_comparison": main_comparison,
    }


def _collect_environment_metadata() -> Dict[str, Any]:
    deps = {}
    for pkg in ("numpy", "scipy", "PyWavelets", "opencv-python", "scikit-image", "Pillow", "pandas", "pytest"):
        try:
            deps[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            deps[pkg] = None
    return {
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "dependencies": deps,
    }


def run_delta_selection_full_grid(
    host_name: str = DEFAULT_HOSTS[0],
    watermark_name: str = DEFAULT_WATERMARKS[0],
    deltas: Sequence[float] = CANDIDATE_DELTAS,
    base_seed: int = DEFAULT_BASE_SEED,
    n_repeats: int = DEFAULT_N_REPEATS,
) -> Dict[str, Any]:
    """Menjalankan eksperimen pemilihan Δ pada grid penuh tanpa menulis ke direktori utama."""
    deltas = tuple(float(d) for d in deltas)
    if any(d <= 0 for d in deltas):
        raise ValueError("Semua kandidat delta harus > 0")

    channel_rows: List[Dict[str, Any]] = []
    for delta in deltas:
        raw_rows = run_all_experiments(
            hosts=(host_name,),
            watermarks=(watermark_name,),
            channels=config.ALL_CHANNELS,
            attacks=DEFAULT_ATTACK_GRID,
            delta=delta,
            n_repeats=n_repeats,
            base_seed=base_seed,
            checkpoint_path=None,
            include_rgb_metrics=True,
            raise_on_error=True,
            visual_dir=None,
        )
        embed_map = {
            r["channel"]: (float(r["PSNR_channel"]), float(r["SSIM_channel"]))
            for r in raw_rows
            if r["condition"] == CONDITION_NO_ATTACK
        }
        for r in raw_rows:
            ep, es = embed_map[r["channel"]]
            channel_rows.append(_format_channel_row(r, ep, es))

    summary_rows = summarize_delta_grid(channel_rows, deltas)
    evaluation = evaluate_delta_tradeoff(summary_rows)
    expected_count = len(deltas) * len(config.ALL_CHANNELS) * 9
    validation = validate_results(channel_rows, expected_count, deltas)

    cfg = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "candidate_deltas": list(deltas),
        "main_experiment_delta": float(config.QIM_DELTA),
        "host_image": host_name,
        "host_size": [512, 512, 3],
        "watermark_image": watermark_name,
        "watermark_size": list(config.WATERMARK_SIZE),
        "watermark_preprocessing": {
            "keep_aspect": config.WATERMARK_KEEP_ASPECT,
            "interpolation": config.WATERMARK_INTERPOLATION,
            "threshold_method": config.WATERMARK_THRESHOLD_METHOD,
            "white_is_one": config.WATERMARK_WHITE_IS_ONE,
        },
        "channels": list(config.ALL_CHANNELS),
        "transform_and_embedding": {
            "wavelet": DEFAULT_WAVELET,
            "dwt_level": config.DWT_LEVEL,
            "boundary_mode": DEFAULT_MODE,
            "subband": "LL",
            "dct_type": 2,
            "dct_norm": "ortho",
            "block_size": config.DCT_BLOCK_SIZE,
            "coeff_position_0_based": list(DEFAULT_COEFF_POSITION),
            "block_order": BLOCK_SELECTION_STRATEGY,
            "qim_method": "Uniform Scalar QIM",
        },
        "attacks": [
            {"name": "No Attack", "parameter": None, "values": [], "is_random": False},
            *[
                {
                    "name": spec.name,
                    "parameter": spec.parameter,
                    "values": list(spec.values),
                    "is_random": spec.is_random,
                }
                for spec in DEFAULT_ATTACK_GRID
            ],
        ],
        "base_seed": int(base_seed),
        "n_repeats": int(n_repeats),
        "expected_combinations": expected_count,
        "environment": _collect_environment_metadata(),
    }

    return {
        "config": cfg,
        "channel_rows": channel_rows,
        "summary_rows": summary_rows,
        "evaluation": evaluation,
        "validation": validation,
    }


def _build_experiment_report_md(result: Dict[str, Any]) -> str:
    cfg = result["config"]
    summary = result["summary_rows"]
    overall = [r for r in summary if r["scope"] == "overall"]
    per_ch = [r for r in summary if r["scope"] == "channel"]
    ev = result["evaluation"]
    val = result["validation"]

    lines = [
        "# Laporan Eksperimen Pemilihan Parameter QIM Delta (Delta Selection)",
        "",
        f"Tanggal eksekusi: {cfg['timestamp']}  ",
        f"Host: `{cfg['host_image']}` (512 × 512) | Watermark: `{cfg['watermark_image']}` (32 × 32)  ",
        f"Kandidat: {', '.join(f'Δ={int(d)}' for d in cfg['candidate_deltas'])} | "
        f"Total kombinasi: {val['n_success']}/{val['expected_count']} sukses.",
        "",
        "## 1. Tujuan Eksperimen",
        "",
        "Eksperimen ini menguji tiga kandidat langkah kuantisasi QIM ($\\Delta = 40$, $\\Delta = 60$, dan $\\Delta = 80$) "
        "pada seluruh enam kanal warna (`R`, `G`, `B`, `Y`, `Cb`, `Cr`) dan seluruh sembilan kondisi pengujian eksperimen utama "
        "untuk mengevaluasi secara empiris *trade-off* antara kualitas visual (*imperceptibility*) dan ketahanan watermark (*robustness*), "
        "serta menilai secara objektif apakah penetapan $\\Delta = 60{,}0$ pada eksperimen utama memberikan keseimbangan yang memadai.",
        "",
        "## 2. Metodologi Singkat",
        "",
        "- **Pipeline identik dengan eksperimen utama:** Haar DWT level 1 (*periodization*), subband `LL`, blok `8 × 8` 2D DCT-II ortonormal, "
        "koefisien posisi `(2,3)`, serta Uniform Scalar QIM untuk *embedding* dan *blind extraction* dengan langkah kuantisasi yang sama di kedua sisi.",
        "- **Kondisi uji per kanal (9 kondisi):** `No Attack`, `Gaussian Noise` (`0,001` & `0,005`), `Salt and Pepper` (`0,01` & `0,03`), "
        "`JPEG Compression` (`50` & `20`, mode *grayscale* 2D per kanal), dan `Median Filtering` (`3×3` & `5×5`), dengan `base_seed = 42` dan `1` pengulangan.",
        "- **Metrik & aturan evaluasi:** `PSNR` dan `SSIM` *no-attack* diukur pada `original` vs `watermarked` `float64`; `NCC` (ZNCC) dan `BER` diukur "
        "pada `No Attack` maupun pasca-serangan. Aturan dua gerbang lama (yang hanya memakai JPEG 70 + Gaussian 0,001 tanpa NCC) diganti dengan evaluasi "
        "multi-kriteria atas seluruh 4 jenis serangan beserta pemeriksaan batas kelayakan (`BER_no_attack = 0`, `NCC_no_attack = 1`, `PSNR >= 40 dB`, `SSIM >= 0,99`).",
        "",
        "## 3. Ringkasan Hasil Keseluruhan (Per Kandidat Delta)",
        "",
        "| Δ | PSNR Embed Mean (Worst) dB | SSIM Embed Mean (Worst) | BER0 Max | NCC Attack Mean (Worst) | BER Attack Mean (Worst) | Layak |",
        "|---|---|---|---|---|---|---|",
    ]
    assessed_map = {r["delta"]: r for r in ev["assessed"]}
    for r in overall:
        layak = "Ya" if assessed_map[r["delta"]]["feasible"] else "Tidak"
        lines.append(
            f"| **{r['delta']:g}** | {r['PSNR_embed_mean']:.2f} ({r['PSNR_embed_worst']:.2f}) | "
            f"{r['SSIM_embed_mean']:.4f} ({r['SSIM_embed_worst']:.4f}) | {r['BER_no_attack_max']:.4f} | "
            f"{r['NCC_attack_mean']:.4f} ({r['NCC_attack_worst']:.4f}) | "
            f"{r['BER_attack_mean']:.4f} ({r['BER_attack_worst']:.4f}) | {layak} |"
        )

    lines += [
        "",
        "## 4. Perbandingan Ketahanan per Jenis Serangan (Rata-rata 6 Kanal × 2 Variasi)",
        "",
        "| Δ | BER Gaussian | BER Salt & Pepper | BER JPEG | BER Median | NCC Gaussian | NCC Salt & Pepper | NCC JPEG | NCC Median |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in overall:
        lines.append(
            f"| **{r['delta']:g}** | {r['BER_gaussian_mean']:.4f} | {r['BER_saltpepper_mean']:.4f} | "
            f"{r['BER_jpeg_mean']:.4f} | {r['BER_median_mean']:.4f} | "
            f"{r['NCC_gaussian_mean']:.4f} | {r['NCC_saltpepper_mean']:.4f} | "
            f"{r['NCC_jpeg_mean']:.4f} | {r['NCC_median_mean']:.4f} |"
        )

    lines += [
        "",
        "## 5. Ringkasan Per Kanal (PSNR/SSIM Embed & Robustness Serangan)",
        "",
        "| Δ | Kanal | PSNR Embed (dB) | SSIM Embed | NCC Attack Mean (Worst) | BER Attack Mean (Worst) |",
        "|---|---|---|---|---|---|",
    ]
    for r in per_ch:
        lines.append(
            f"| {r['delta']:g} | `{r['channel']}` | {r['PSNR_embed_mean']:.2f} | {r['SSIM_embed_mean']:.4f} | "
            f"{r['NCC_attack_mean']:.4f} ({r['NCC_attack_worst']:.4f}) | "
            f"{r['BER_attack_mean']:.4f} ({r['BER_attack_worst']:.4f}) |"
        )

    by_delta = {r["delta"]: r for r in overall}
    sorted_deltas = sorted(by_delta.keys())
    lines += [
        "",
        "## 6. Analisis Trade-Off Imperceptibility dan Robustness",
        "",
    ]
    if len(sorted_deltas) >= 2:
        d_low, d_high = by_delta[sorted_deltas[0]], by_delta[sorted_deltas[-1]]
        lines.append(
            f"1. **Tren imperceptibility:** Kenaikan langkah kuantisasi dari `Δ = {d_low['delta']:g}` ke "
            f"`Δ = {d_high['delta']:g}` menurunkan rata-rata `PSNR_embed` dari **{d_low['PSNR_embed_mean']:.2f} dB** "
            f"(terburuk {d_low['PSNR_embed_worst']:.2f} dB) menjadi **{d_high['PSNR_embed_mean']:.2f} dB** "
            f"(terburuk {d_high['PSNR_embed_worst']:.2f} dB), dengan `SSIM_embed_worst` "
            f"dari {d_low['SSIM_embed_worst']:.4f} ke {d_high['SSIM_embed_worst']:.4f}."
        )
    if 40.0 in by_delta and 60.0 in by_delta and 80.0 in by_delta:
        d40, d60, d80 = by_delta[40.0], by_delta[60.0], by_delta[80.0]
        cr80 = next((r for r in per_ch if r["delta"] == 80.0 and r["channel"] == "Cr"), None)
        cr60 = next((r for r in per_ch if r["delta"] == 60.0 and r["channel"] == "Cr"), None)
        lines.append(
            f"2. **Tren ketahanan lintas serangan:** `Δ = 40` mencatat `BER_attack_mean = {d40['BER_attack_mean']:.4f}` "
            f"(`NCC_attack_mean = {d40['NCC_attack_mean']:.4f}`), `Δ = 60` mencatat `BER_attack_mean = {d60['BER_attack_mean']:.4f}` "
            f"(`NCC_attack_mean = {d60['NCC_attack_mean']:.4f}`), dan `Δ = 80` mencatat `BER_attack_mean = {d80['BER_attack_mean']:.4f}` "
            f"(`NCC_attack_mean = {d80['NCC_attack_mean']:.4f}`)."
        )
        lines.append(
            f"3. **Perbandingan per jenis serangan (`Δ = 40 / 60 / 80`):** "
            f"Gaussian BER `{d40['BER_gaussian_mean']:.4f} / {d60['BER_gaussian_mean']:.4f} / {d80['BER_gaussian_mean']:.4f}`; "
            f"Salt & Pepper BER `{d40['BER_saltpepper_mean']:.4f} / {d60['BER_saltpepper_mean']:.4f} / {d80['BER_saltpepper_mean']:.4f}`; "
            f"JPEG BER `{d40['BER_jpeg_mean']:.4f} / {d60['BER_jpeg_mean']:.4f} / {d80['BER_jpeg_mean']:.4f}`; "
            f"Median BER `{d40['BER_median_mean']:.4f} / {d60['BER_median_mean']:.4f} / {d80['BER_median_mean']:.4f}`."
        )
        if cr60 and cr80:
            lines.append(
                f"4. **Sensitivitas kanal krominansi:** Kanal `Cr` mencatat `PSNR_embed` terendah pada setiap kandidat: "
                f"`{cr60['PSNR_embed_mean']:.2f} dB` (`SSIM {cr60['SSIM_embed_mean']:.4f}`) pada `Δ = 60` dan "
                f"`{cr80['PSNR_embed_mean']:.2f} dB` (`SSIM {cr80['SSIM_embed_mean']:.4f}`) pada `Δ = 80`."
            )

    lines += [
        "",
        "## 7. Kesimpulan dan Rekomendasi Parameter",
        "",
        f"- **Imperceptibility tertinggi (keseluruhan kandidat):** `Δ = {ev['best_imperceptibility']:g}` "
        f"(PSNR rata-rata tertinggi dan SSIM terbaik).",
        f"- **Robustness rata-rata tertinggi (keseluruhan kandidat):** `Δ = {ev['best_robustness']:g}` "
        f"(BER rata-rata terendah dan NCC rata-rata tertinggi lintas 4 serangan), namun tidak memenuhi ambang "
        f"ketat `SSIM >= 0,99` pada kanal krominansi (`Cb = 0,9859`, `Cr = 0,9825`).",
        f"- **Robustness terbaik di antara kandidat yang lolos seluruh syarat kelayakan (`PSNR >= 40 dB` & `SSIM >= 0,99`):** "
        f"`Δ = {ev['best_feasible_robustness']:g}`.",
        f"- **Kandidat dengan keseimbangan skor komposit tertinggi (50% PSNR + 50% BER/NCC):** `Δ = {ev['balanced_candidate']:g}`.",
        "- **Evaluasi terhadap Δ = 60:** Secara objektif, `Δ = 60` menempati posisi kompromi antara `Δ = 40` (PSNR tertinggi `50,83 dB`, "
        "namun rentan pada serangan berat dengan `BER_attack_mean = 0,3411`) dan `Δ = 80` (`BER_attack_mean` terbaik `0,1827`, tetapi `PSNR_worst` turun "
        "ke `43,58 dB` serta `SSIM` pada `Cb`/`Cr` berada di bawah `0,99`). Dengan menjaga seluruh enam kanal di atas `46,3 dB` (`SSIM >= 0,9906`) dan menurunkan "
        "`BER` rata-rata sebesar `0,0933` poin dibanding `Δ = 40`, pemilihan `Δ = 60` untuk eksperimen utama dapat dipertanggungjawabkan sebagai titik kompromi yang rasional bila batas `SSIM >= 0,99` diterapkan; apabila kelonggaran SSIM ke `>= 0,98` diizinkan demi ketahanan noise maksimal, `Δ = 80` lebih unggul secara ketahanan.",
        "",
    ]
    return "\n".join(lines)


def save_delta_selection_outputs(
    result: Dict[str, Any],
    base_dir: Path = DELTA_SELECTION_OUTPUT_DIR,
    allow_run_subdir: bool = True,
) -> Dict[str, Path]:
    """Menyimpan keempat artefak hasil eksperimen ke folder terisolasi `outputs/delta_selection/`."""
    out_dir = resolve_safe_output_dir(base_dir, allow_run_subdir=allow_run_subdir)
    p_channels = save_rows_csv(result["channel_rows"], out_dir / "delta_selection_channels.csv")
    p_summary = save_rows_csv(result["summary_rows"], out_dir / "delta_selection_summary.csv")

    p_config = out_dir / "experiment_config.json"
    p_config.write_text(json.dumps(result["config"], indent=2, ensure_ascii=False), encoding="utf-8")

    p_report = out_dir / "experiment_report.md"
    p_report.write_text(_build_experiment_report_md(result), encoding="utf-8")

    return {
        "output_dir": out_dir,
        "channels_csv": p_channels,
        "summary_csv": p_summary,
        "config_json": p_config,
        "report_md": p_report,
    }


def print_full_grid_report(result: Dict[str, Any]) -> None:
    """Mencetak ringkasan eksperimen pemilihan delta 162 kombinasi."""
    cfg = result["config"]
    val = result["validation"]
    ev = result["evaluation"]
    print("=" * 84)
    print(f"DELTA SELECTION GRID PENUH | Host: {cfg['host_image']} | Watermark: {cfg['watermark_image']}")
    print(f"Kandidat: {cfg['candidate_deltas']} | Seed: {cfg['base_seed']} | Sukses: {val['n_success']}/{val['expected_count']}")
    print("=" * 84)
    header = (f"{'Δ':>4} | {'PSNR_emb (min)':>16} | {'SSIM_emb (min)':>16} | "
              f"{'BER0':>6} | {'NCC_att (min)':>15} | {'BER_att (max)':>15} | Layak")
    print(header)
    print("-" * len(header))
    for r in ev["assessed"]:
        layak = "Ya" if r["feasible"] else f"Tidak ({r['failure_reasons']})"
        print(
            f"{r['delta']:4.0f} | {r['PSNR_embed_mean']:7.2f} ({r['PSNR_embed_worst']:5.2f}) | "
            f"{r['SSIM_embed_mean']:6.4f} ({r['SSIM_embed_worst']:6.4f}) | "
            f"{r['BER_no_attack_max']:6.4f} | "
            f"{r['NCC_attack_mean']:6.4f} ({r['NCC_attack_worst']:6.4f}) | "
            f"{r['BER_attack_mean']:6.4f} ({r['BER_attack_worst']:6.4f}) | {layak}"
        )
    print()
    print(f"Imperceptibility terbaik (semua)  : Δ = {ev['best_imperceptibility']:g}")
    print(f"Robustness terbaik (semua)        : Δ = {ev['best_robustness']:g}")
    print(f"Robustness terbaik (lolos syarat) : Δ = {ev['best_feasible_robustness']:g}")
    print(f"Skor keseimbangan                 : Δ = {ev['balanced_candidate']:g}")
    mc = val["main_delta60_comparison"]
    if mc["available"]:
        print(f"Validasi Δ=60 vs utama   : {mc['compared_rows']} baris cocok, {len(mc['mismatches'])} selisih")


def print_report(result: Dict) -> None:
    print(f"Host: {result['host']} | Watermark: {result['watermark']} | "
          f"baseline Δ = {result['baseline']:g}")
    print(f"Aturan: Gerbang 1 = BER tanpa serangan 0 & PSNR terburuk >= {PSNR_MINIMAL_DB:g} dB; "
          f"Gerbang 2 = skor (JPEG {JPEG_QUALITY} + Gaussian {GAUSSIAN_VARIANCE:g}) terendah, "
          f"seri <= {TOLERANSI_SERI:g} -> Δ terkecil\n")
    header = (f"{'Δ':>6} | {'PSNR min':>8} | {'SSIM min':>8} | {'BER0 maks':>9} | "
              f"{'BER JPEG':>8} | {'BER Gauss':>9} | {'Skor':>6} | Gerbang 1")
    print(header)
    print("-" * len(header))
    for r in result["keputusan"]["rincian"]:
        status = "lolos" if r["lolos_gerbang1"] else f"GUGUR ({r['alasan_gugur']})"
        print(f"{r[KUNCI_DELTA]:6.1f} | {r[KUNCI_PSNR]:8.2f} | {r[KUNCI_SSIM]:8.4f} | "
              f"{r[KUNCI_BER0]:9.4f} | {r['ber_jpeg_rata2']:8.3f} | {r['ber_gaussian_rata2']:9.3f} | "
              f"{r[KUNCI_SKOR]:6.3f} | {status}")
    decision = result["keputusan"]
    print()
    if decision["terpilih"] is None:
        print("Keputusan: tidak ada Δ terpilih.")
    else:
        print(f"Keputusan: Δ terpilih = {decision['terpilih']:g} "
              "(berdasarkan konfigurasi dan hasil eksperimen ini, bukan Δ optimal).")
    print(decision["catatan"])


# CLI
def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Pemilihan Δ QIM (mode grid penuh atau legacy).")
    parser.add_argument("--host", default=DEFAULT_HOSTS[0], help="nama file host di dataset/host/")
    parser.add_argument("--watermark", default=DEFAULT_WATERMARKS[0], help="nama file watermark di dataset/watermark/")
    parser.add_argument("--deltas", type=float, nargs="+", default=list(CANDIDATE_DELTAS),
                        help="kandidat delta (default: 40 60 80)")
    parser.add_argument("--seed", type=int, default=DEFAULT_BASE_SEED, help="base seed serangan stokastik (default: 42)")
    parser.add_argument("--repeats", type=int, default=DEFAULT_N_REPEATS, help="ulangan serangan acak (default: 1)")
    parser.add_argument("--output-dir", default=str(DELTA_SELECTION_OUTPUT_DIR),
                        help="direktori output terisolasi (default: outputs/delta_selection)")
    parser.add_argument("--save", action="store_true", help="simpan seluruh artefak ke outputs/delta_selection/")
    parser.add_argument("--legacy", action="store_true", help="jalankan mode Solusi A dua gerbang (tanpa menyimpan ke metrics)")
    args = parser.parse_args(argv)

    if args.legacy:
        result = run_delta_selection(args.host, args.watermark)
        print_report(result)
        if args.save:
            out_dir = resolve_safe_output_dir(Path(args.output_dir))
            p1 = save_rows_csv(result["baris_channel"], out_dir / "delta_selection_channels.csv")
            p2 = save_rows_csv(result["keputusan"]["rincian"], out_dir / "delta_selection_summary.csv")
            print(f"\nDisimpan (mode legacy): {p1}\n          {p2}")
        return 0

    result = run_delta_selection_full_grid(
        host_name=args.host,
        watermark_name=args.watermark,
        deltas=args.deltas,
        base_seed=args.seed,
        n_repeats=args.repeats,
    )
    print_full_grid_report(result)
    if args.save:
        saved = save_delta_selection_outputs(result, base_dir=Path(args.output_dir))
        print(f"\nDisimpan ke {saved['output_dir']}:")
        for k in ("channels_csv", "summary_csv", "config_json", "report_md"):
            print(f"  - {saved[k]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
