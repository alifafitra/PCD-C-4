"""
experiment_runner.py - Pengatur alur eksperimen watermarking (Package 04, Tahap 3).

Modul ini HANYA mengatur alur: memanggil fungsi Package 01-03, attack_simulation.py
(Tahap 1), dan evaluation.py (Tahap 2), lalu mengumpulkan hasilnya dalam list[dict].
Tidak ada algoritma embedding, extraction, serangan, atau metrik yang ditulis ulang
di sini. Modul ini TIDAK membuat CSV/grafik (itu report_generator.py, Tahap 4).

ALUR SATU KOMBINASI (host x watermark x channel)  -> run_combination()
    1. embed_channel(): prepare_embedding_coefficients -> embed_watermark_qim ->
       reconstruct_from_embedding_coefficients (float64, tidak di-clip) ->
       base_u8 = clip(rint(.), 0, 255) uint8.  DILAKUKAN SATU KALI per kombinasi.
    2. No Attack : ekstraksi dari base_u8; PSNR/SSIM channel (asli <-> watermarked
                   float64), PSNR/SSIM RGB utuh (tambahan), NCC dan BER.
    3. With Attack: tiap kondisi serangan memberi serangan pada base_u8 yang SAMA
                   (fungsi serangan bekerja pada salinan), ekstraksi, lalu NCC, BER,
                   dan PSNR/SSIM pasca-serangan (base_u8 <-> terserang).

OBJEK PEMBANDING
    PSNR_channel / SSIM_channel : channel asli      <-> channel watermarked (float64)
    PSNR_rgb     / SSIM_rgb     : host RGB asli     <-> RGB hasil perakitan (uint8);
                                  hanya baris No Attack, tambahan saja
    NCC / BER                   : watermark asli    <-> watermark hasil ekstraksi
    PSNR_attack  / SSIM_attack  : base_u8           <-> channel terserang
    Metrik yang tidak dihitung pada suatu baris bernilai None (BUKAN 0). Baris serangan
    tidak mengulang PSNR/SSIM embedding agar tidak terhitung ganda di Tahap 4.

JUMLAH BARIS (default): 6 channel x (1 No Attack + 15 kondisi serangan) = 96 bila tiap
kondisi dijalankan sekali. Serangan acak (Gaussian, Salt & Pepper) diulang `n_repeats`
kali (default 10): 6 x (1 + 7 + 8 x 10) = 528 baris per pasangan host-watermark.

SEED: seed tiap serangan acak diturunkan secara deterministik dari (seed awal, nama
serangan, parameter, nomor ulangan) oleh derive_seed(); SAMA untuk semua channel
(perbandingan berpasangan). Serangan deterministik (JPEG, median) tidak memakai seed.

KEGAGALAN: tiap skenario dijalankan dalam try/except. Baris yang gagal berstatus
"failed", seluruh metriknya None, dan mencatat tahap (error_stage: load, embedding,
attack, extraction, evaluation) serta pesan error. Jumlah baris tetap lengkap. Gunakan
raise_on_error=True untuk melempar ulang error (berguna untuk mencari kesalahan integrasi).

Menjalankan (dari folder root proyek):
    python -m modules.experiment_runner
    python -m modules.experiment_runner --repeats 1 --checkpoint outputs/metrics/run.jsonl
"""
from __future__ import annotations

import argparse
import json
import logging
import numbers
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, NamedTuple, Optional, Sequence

import numpy as np

import config
from modules.attack_simulation import (
    gaussian_noise,
    jpeg_compression,
    median_filtering,
    salt_and_pepper,
)
from modules.color_conversion import (
    get_six_channels,
    merge_rgb,
    merge_ycbcr,
    rgb_to_ycbcr,
    split_rgb,
    split_ycbcr,
    ycbcr_to_rgb_uint8,
)
from modules.evaluation import evaluate_imperceptibility, evaluate_robustness
from modules.hybrid_dwt_dct import (
    extract_dct_coefficients,
    prepare_embedding_coefficients,
    reconstruct_from_embedding_coefficients,
)
from modules.image_loader import load_host_image, load_watermark_image
from modules.preprocessing import preprocess_host, preprocess_watermark
from modules.qim_embedding import embed_watermark_qim
from modules.qim_extraction import extract_watermark_qim

__all__ = [
    "AttackSpec",
    "DEFAULT_ATTACK_GRID",
    "EmbeddedChannel",
    "derive_seed",
    "embed_channel",
    "expected_row_count",
    "run_no_attack_experiment",
    "run_attack_experiment",
    "run_combination",
    "run_all_experiments",
]

logger = logging.getLogger(__name__)


# ===========================================================================
# Konfigurasi eksperimen (satu tempat; grid belum dipindahkan ke config.py)
# ===========================================================================

@dataclass(frozen=True)
class AttackSpec:
    """Satu jenis serangan beserta variasi parameternya."""
    name: str               # nama pada kolom attack_type
    key: str                # singkatan untuk experiment_id
    function: Callable      # fungsi di attack_simulation.py
    parameter: str          # nama argumen yang divariasikan pada `function`
    values: tuple           # nilai-nilai parameter
    is_random: bool         # True: dijalankan n_repeats kali dengan seed turunan


DEFAULT_ATTACK_GRID = (
    AttackSpec("Gaussian Noise", "gaussian", gaussian_noise, "variance",
               (0.001, 0.005), True),
    AttackSpec("Salt and Pepper", "saltpepper", salt_and_pepper, "amount",
               (0.01, 0.03), True),
    AttackSpec("JPEG Compression", "jpeg", jpeg_compression, "quality",
               (50, 20), False),
    AttackSpec("Median Filtering", "median", median_filtering, "kernel_size",
               (3, 5), False),
)

DEFAULT_HOSTS = ("4.2.03.png",)
DEFAULT_WATERMARKS = ("logo.png",)
DEFAULT_N_REPEATS = 1
DEFAULT_BASE_SEED = 42

CONDITION_NO_ATTACK = "No Attack"
CONDITION_WITH_ATTACK = "With Attack"

METRIC_KEYS = (
    "PSNR_channel", "SSIM_channel", "PSNR_rgb", "SSIM_rgb",
    "NCC", "BER", "PSNR_attack", "SSIM_attack",
)
ROW_KEYS = (
    "experiment_id", "host_image", "watermark_image", "color_space", "channel",
    "condition", "attack_type", "attack_parameter", "repeat", "seed", "qim_delta",
) + METRIC_KEYS + ("status", "error_stage", "error_message", "duration_s")


class Scenario(NamedTuple):
    """Satu skenario pada sebuah kombinasi. spec=None berarti No Attack."""
    spec: Optional[AttackSpec]
    value: Any
    repeat: Optional[int]
    seed: Optional[int]


@dataclass
class EmbeddedChannel:
    """
    Hasil embedding SATU channel; dipakai bersama oleh No Attack dan semua serangan.
    Array `original`, `watermarked`, dan `base_u8` dibuat read-only agar tidak
    terubah tanpa sengaja (mencoba menulis akan memicu error, bukan diam-diam).
    """
    host_name: str
    watermark_name: str
    color_space: str
    channel: str
    delta: float
    watermark: np.ndarray       # (32, 32) uint8 {0,1}
    host_rgb: np.ndarray        # (H, W, 3) uint8
    original: np.ndarray        # channel asli 2D
    watermarked: np.ndarray     # channel watermarked float64 (tidak dibulatkan)
    base_u8: np.ndarray         # watermarked dibulatkan + di-clip, uint8; sumber serangan


# ===========================================================================
# Fungsi pembantu
# ===========================================================================

def _color_space_of(channel: str) -> str:
    """'RGB' untuk R/G/B, 'YCbCr' untuk Y/Cb/Cr; selain itu ValueError."""
    if channel in config.RGB_CHANNELS:
        return "RGB"
    if channel in config.YCBCR_CHANNELS:
        return "YCbCr"
    raise ValueError(f"Channel tidak dikenal: {channel!r}; pilih dari {config.ALL_CHANNELS}")


def derive_seed(base_seed: int, attack: str, parameter: Any, repeat: int) -> int:
    """
    Seed deterministik (int >= 0) dari (seed awal, nama serangan, parameter, ulangan).

    Memakai zlib.crc32 dan np.random.SeedSequence (BUKAN hash() bawaan Python, yang
    berubah tiap proses) sehingga hasilnya sama di setiap run dan setiap mesin.
    Tidak bergantung pada channel: semua channel menerima noise yang sama.
    """
    key = [
        int(base_seed),
        zlib.crc32(str(attack).encode("utf-8")),
        zlib.crc32(format(parameter, "g").encode("utf-8")),
        int(repeat),
    ]
    return int(np.random.SeedSequence(key).generate_state(1)[0])


def _scenarios(
    attacks: Sequence[AttackSpec], n_repeats: int, base_seed: int
) -> Iterator[Scenario]:
    """Urutan skenario satu kombinasi: No Attack, lalu tiap serangan x parameter x ulangan."""
    yield Scenario(None, None, None, None)
    for spec in attacks:
        repeats = n_repeats if spec.is_random else 1
        for value in spec.values:
            for r in range(repeats):
                if spec.is_random:
                    yield Scenario(spec, value, r, derive_seed(base_seed, spec.name, value, r))
                else:
                    yield Scenario(spec, value, None, None)


def _experiment_id(host_name: str, watermark_name: str, channel: str, sc: Scenario) -> str:
    """ID unik yang terbaca manusia, mis. 4.2.03_logo_RGB_R_gaussian_0.001_r03."""
    parts = [Path(host_name).stem, Path(watermark_name).stem, _color_space_of(channel), channel]
    if sc.spec is None:
        parts.append("no_attack")
    else:
        parts += [sc.spec.key, format(sc.value, "g")]
        # Repeat ke-0 adalah skenario pertama dan tidak perlu suffix. Repeat
        # berikutnya tetap diberi nomor agar ID tetap unik saat repeats > 1.
        if sc.repeat is not None and sc.repeat > 0:
            parts.append(f"r{sc.repeat:02d}")
    return "_".join(parts)


def _blank_row(host_name, watermark_name, channel, delta, sc: Scenario) -> Dict[str, Any]:
    """Baris baru: identitas terisi, semua metrik None, status belum diketahui."""
    row: Dict[str, Any] = {key: None for key in ROW_KEYS}
    row.update({
        "experiment_id": _experiment_id(host_name, watermark_name, channel, sc),
        "host_image": host_name,
        "watermark_image": watermark_name,
        "color_space": _color_space_of(channel),
        "channel": channel,
        "condition": CONDITION_NO_ATTACK if sc.spec is None else CONDITION_WITH_ATTACK,
        "attack_type": None if sc.spec is None else sc.spec.name,
        "attack_parameter": sc.value,
        "repeat": sc.repeat,
        "seed": sc.seed,
        "qim_delta": float(delta),
    })
    return row


def _mark_failed(row: Dict[str, Any], stage: str, exc) -> None:
    """Menandai baris gagal: SEMUA metrik dikembalikan ke None (bukan 0)."""
    for key in METRIC_KEYS:
        row[key] = None
    row["status"] = "failed"
    row["error_stage"] = stage
    row["error_message"] = exc if isinstance(exc, str) else f"{type(exc).__name__}: {exc}"


def _failed_row(host_name, watermark_name, channel, delta, sc, stage, exc) -> Dict[str, Any]:
    row = _blank_row(host_name, watermark_name, channel, delta, sc)
    _mark_failed(row, stage, exc)
    return row


def _extract(channel_u8: np.ndarray, watermark_shape, delta: float) -> np.ndarray:
    """Extraction Package 02-03: channel 2D -> watermark biner."""
    coefficients = extract_dct_coefficients(channel_u8)
    recovered, _ = extract_watermark_qim(coefficients, watermark_shape, delta)
    return recovered


def _assemble_rgb(emb: EmbeddedChannel) -> np.ndarray:
    """
    Merakit host RGB utuh (uint8) yang channel pembawanya sudah ter-watermark, memakai
    fungsi color_conversion yang sudah ada (tidak ada konversi baru):
        RGB  : channel R/G/B pembawa diganti base_u8 (uint8), lainnya dari host asli.
        YCbCr: host -> YCbCr float64, channel pembawa diganti watermarked (float64),
               lalu ycbcr_to_rgb_uint8 (clip + pembulatan).
    """
    if emb.color_space == "RGB":
        parts = list(split_rgb(emb.host_rgb))
        parts[config.RGB_CHANNELS.index(emb.channel)] = emb.base_u8
        return merge_rgb(*parts)
    parts = list(split_ycbcr(rgb_to_ycbcr(emb.host_rgb)))
    parts[config.YCBCR_CHANNELS.index(emb.channel)] = emb.watermarked
    return ycbcr_to_rgb_uint8(merge_ycbcr(*parts))


# ===========================================================================
# A. Embedding (sekali per kombinasi)
# ===========================================================================

def embed_channel(
    host_name: str,
    watermark_name: str,
    host_rgb: np.ndarray,
    watermark: np.ndarray,
    channel: str,
    delta: float,
) -> EmbeddedChannel:
    """
    Embedding Δ=`delta` pada SATU channel host dengan fungsi Package 02-03 apa adanya
    (alur sama dengan delta_selection.evaluate_candidate).

    Args:
        host_name, watermark_name: nama file (hanya untuk identitas hasil).
        host_rgb : host RGB (H, W, 3) uint8 hasil preprocess_host().
        watermark: watermark biner (32, 32) uint8 hasil preprocess_watermark().
        channel  : salah satu dari config.ALL_CHANNELS.
        delta    : quantization step QIM (> 0).

    Returns:
        EmbeddedChannel (array di dalamnya read-only).
    """
    color_space = _color_space_of(channel)
    original = get_six_channels(host_rgb)[channel]
    coefficients, context = prepare_embedding_coefficients(original)
    modified, _ = embed_watermark_qim(coefficients, watermark, delta)
    watermarked = reconstruct_from_embedding_coefficients(context, modified)   # float64
    base_u8 = np.clip(np.rint(watermarked), 0, 255).astype(np.uint8)
    for arr in (original, watermarked, base_u8):
        arr.flags.writeable = False
    return EmbeddedChannel(
        host_name=host_name, watermark_name=watermark_name, color_space=color_space,
        channel=channel, delta=float(delta), watermark=watermark, host_rgb=host_rgb,
        original=original, watermarked=watermarked, base_u8=base_u8,
    )


# ===========================================================================
# B. Satu skenario
# ===========================================================================

def run_no_attack_experiment(
    emb: EmbeddedChannel,
    include_rgb_metrics: bool = True,
    raise_on_error: bool = False,
    vm: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Skenario No Attack: ekstraksi dari base_u8, lalu imperceptibility dan robustness.

    Mengisi PSNR_channel, SSIM_channel, (PSNR_rgb, SSIM_rgb bila include_rgb_metrics),
    NCC, BER. PSNR_attack/SSIM_attack tetap None.
    """
    sc = Scenario(None, None, None, None)
    row = _blank_row(emb.host_name, emb.watermark_name, emb.channel, emb.delta, sc)
    start = time.perf_counter()
    stage = "extraction"
    try:
        recovered = _extract(emb.base_u8, emb.watermark.shape, emb.delta)
        stage = "evaluation"
        host_rgb = watermarked_rgb = None
        if include_rgb_metrics:
            host_rgb, watermarked_rgb = emb.host_rgb, _assemble_rgb(emb)
        row.update(evaluate_imperceptibility(
            emb.original, emb.watermarked, host_rgb, watermarked_rgb))
        row.update(evaluate_robustness(emb.watermark, recovered))
        row["status"] = "success"
        if vm is not None:
            if watermarked_rgb is None:
                watermarked_rgb = _assemble_rgb(emb)
            vm.save_experiment_visual(
                row["experiment_id"], watermarked_rgb, recovered, save_attacked=False
            )
    except Exception as exc:
        _mark_failed(row, stage, exc)
        if raise_on_error:
            raise
    row["duration_s"] = time.perf_counter() - start
    return row


def run_attack_experiment(
    emb: EmbeddedChannel,
    scenario: Scenario,
    raise_on_error: bool = False,
    vm: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Skenario With Attack: serangan pada base_u8 (salinan; sumber tidak berubah),
    ekstraksi dari hasil serangan, lalu NCC, BER, PSNR_attack, SSIM_attack.
    """
    if scenario.spec is None:
        raise ValueError("run_attack_experiment membutuhkan skenario serangan; "
                         "gunakan run_no_attack_experiment untuk No Attack.")
    spec = scenario.spec
    row = _blank_row(emb.host_name, emb.watermark_name, emb.channel, emb.delta, scenario)
    start = time.perf_counter()
    stage = "attack"
    try:
        kwargs = {spec.parameter: scenario.value}
        if spec.is_random:
            kwargs["seed"] = scenario.seed
        attacked = spec.function(emb.base_u8, **kwargs)
        stage = "extraction"
        recovered = _extract(attacked, emb.watermark.shape, emb.delta)
        stage = "evaluation"
        row.update(evaluate_robustness(emb.watermark, recovered, emb.original, attacked))
        row["status"] = "success"
        if vm is not None:
            from modules.visual_manager import assemble_attacked_rgb
            attacked_rgb = assemble_attacked_rgb(
                emb.host_rgb, attacked, emb.color_space, emb.channel
            )
            vm.save_experiment_visual(row["experiment_id"], attacked_rgb, recovered)
    except Exception as exc:
        _mark_failed(row, stage, exc)
        if raise_on_error:
            raise
    row["duration_s"] = time.perf_counter() - start
    return row


# ===========================================================================
# C. Satu kombinasi dan seluruh eksperimen
# ===========================================================================

def run_combination(
    host_name: str,
    watermark_name: str,
    host_rgb: np.ndarray,
    watermark: np.ndarray,
    channel: str,
    delta: float = config.QIM_DELTA,
    attacks: Sequence[AttackSpec] = DEFAULT_ATTACK_GRID,
    n_repeats: int = DEFAULT_N_REPEATS,
    base_seed: int = DEFAULT_BASE_SEED,
    include_rgb_metrics: bool = True,
    raise_on_error: bool = False,
    on_row: Optional[Callable[[Dict[str, Any]], None]] = None,
    vm: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """
    Menjalankan SEMUA skenario (No Attack + semua serangan) untuk satu kombinasi dengan
    SATU embedding. Bila embedding gagal, semua skenario kombinasi ini dicatat gagal
    (error_stage='embedding') sehingga jumlah baris tetap lengkap.

    Args:
        host_rgb, watermark: hasil preprocess_host() dan preprocess_watermark().
        on_row: callback opsional yang dipanggil untuk setiap baris begitu selesai
                (dipakai untuk checkpoint dan progress).
        (parameter lain: lihat run_all_experiments)

    Returns:
        list[dict] satu baris per skenario, urutan: No Attack lalu serangan.
    """
    _color_space_of(channel)    # channel tidak dikenal = kesalahan pemanggil -> ValueError
    scenarios = list(_scenarios(attacks, n_repeats, base_seed))
    rows: List[Dict[str, Any]] = []

    def emit(row: Dict[str, Any]) -> None:
        rows.append(row)
        if on_row is not None:
            on_row(row)

    try:
        emb = embed_channel(host_name, watermark_name, host_rgb, watermark, channel, delta)
        if vm is not None:
            watermarked_rgb = _assemble_rgb(emb)
            vm.save_embedding_result(watermarked_rgb, emb.color_space, emb.channel, emb.base_u8)
    except Exception as exc:
        if raise_on_error:
            raise
        for sc in scenarios:
            emit(_failed_row(host_name, watermark_name, channel, delta, sc, "embedding", exc))
        return rows

    for sc in scenarios:
        if sc.spec is None:
            emit(run_no_attack_experiment(emb, include_rgb_metrics, raise_on_error, vm=vm))
        else:
            emit(run_attack_experiment(emb, sc, raise_on_error, vm=vm))
    return rows


def _check_int(value, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(f"{name} harus bilangan bulat, diterima {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} harus >= {minimum}, diterima {value}")
    return int(value)


def _check_unique(items: Sequence, name: str) -> list:
    items = list(items)
    if not items:
        raise ValueError(f"{name} tidak boleh kosong")
    if len(set(items)) != len(items):
        raise ValueError(f"{name} tidak boleh berisi duplikat: {items}")
    return items


def expected_row_count(
    hosts: Sequence[str] = DEFAULT_HOSTS,
    watermarks: Sequence[str] = DEFAULT_WATERMARKS,
    channels: Sequence[str] = config.ALL_CHANNELS,
    attacks: Sequence[AttackSpec] = DEFAULT_ATTACK_GRID,
    n_repeats: int = DEFAULT_N_REPEATS,
) -> int:
    """Jumlah baris yang HARUS dihasilkan run_all_experiments() (untuk pemeriksaan G4)."""
    per_channel = 1 + sum(
        len(spec.values) * (n_repeats if spec.is_random else 1) for spec in attacks
    )
    return len(list(hosts)) * len(list(watermarks)) * len(list(channels)) * per_channel


def _load_all(names: Sequence[str], loader, preprocessor) -> Dict[str, tuple]:
    """Muat dan siapkan semua citra sekali; kegagalan dicatat per nama, tidak menghentikan."""
    loaded: Dict[str, tuple] = {}
    for name in names:
        try:
            loaded[name] = (preprocessor(loader(name)), None)
        except Exception as exc:
            loaded[name] = (None, exc)
    return loaded


def run_all_experiments(
    hosts: Sequence[str] = DEFAULT_HOSTS,
    watermarks: Sequence[str] = DEFAULT_WATERMARKS,
    channels: Sequence[str] = config.ALL_CHANNELS,
    attacks: Sequence[AttackSpec] = DEFAULT_ATTACK_GRID,
    delta: float = config.QIM_DELTA,
    n_repeats: int = DEFAULT_N_REPEATS,
    base_seed: int = DEFAULT_BASE_SEED,
    checkpoint_path: Optional[Any] = None,
    progress: Optional[Callable[[int, int, Dict[str, Any]], None]] = None,
    include_rgb_metrics: bool = True,
    raise_on_error: bool = False,
    visual_dir: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """
    Menjalankan seluruh eksperimen: setiap (host x watermark x channel) di-embed SATU
    kali, lalu dievaluasi pada No Attack dan semua kondisi serangan.

    Args:
        hosts, watermarks: nama file di dataset/host/ dan dataset/watermark/
                           (default: hanya 4.2.03.png dan logo.png).
        channels   : subset config.ALL_CHANNELS (default keenam channel).
        attacks    : daftar AttackSpec (default DEFAULT_ATTACK_GRID: 15 kondisi).
        delta      : quantization step QIM (default config.QIM_DELTA).
        n_repeats  : jumlah ulangan serangan acak (Gaussian, Salt & Pepper). Default 10.
        base_seed  : seed awal (int >= 0) untuk derive_seed(). Default 42.
        checkpoint_path: bila diisi, setiap baris ditambahkan ke berkas .jsonl begitu
                   selesai (berkas ditimpa di awal run; tidak ada fitur resume).
                   Nilai NaN ditulis sebagai NaN (dapat dibaca json.loads Python).
        progress   : callback opsional progress(selesai, total, baris).
        include_rgb_metrics: hitung PSNR_rgb/SSIM_rgb pada baris No Attack.
        raise_on_error: True -> kesalahan skenario dilempar ulang (untuk debugging).
        visual_dir : direktori untuk menyimpan gambar aktual tiap tahapan eksperimen.

    Returns:
        list[dict]; panjangnya sama dengan expected_row_count(...). Kunci tiap baris =
        ROW_KEYS. Baris gagal berstatus "failed" dengan metrik None.

    Raises:
        TypeError/ValueError: argumen tidak valid (channel tidak dikenal, duplikat,
        n_repeats < 1, seed negatif, delta <= 0). Kesalahan per skenario TIDAK
        melempar error kecuali raise_on_error=True.
    """
    hosts = _check_unique(hosts, "hosts")
    watermarks = _check_unique(watermarks, "watermarks")
    channels = _check_unique(channels, "channels")
    for ch in channels:
        _color_space_of(ch)
    attacks = list(attacks)
    keys = [spec.key for spec in attacks]       # attacks kosong = hanya No Attack (sah)
    if len(set(keys)) != len(keys):
        raise ValueError(f"kunci serangan tidak boleh duplikat: {keys}")
    n_repeats = _check_int(n_repeats, "n_repeats", 1)
    base_seed = _check_int(base_seed, "base_seed", 0)
    if isinstance(delta, bool) or not isinstance(delta, numbers.Real) or not delta > 0:
        raise ValueError(f"delta harus bilangan positif, diterima {delta!r}")

    total = expected_row_count(hosts, watermarks, channels, attacks, n_repeats)
    host_images = _load_all(hosts, load_host_image, preprocess_host)
    watermark_images = _load_all(watermarks, load_watermark_image, preprocess_watermark)

    vm = None
    if visual_dir is not None:
        from modules.visual_manager import VisualManager
        vm = VisualManager(visual_dir)
        for h_name in hosts:
            h_rgb, _ = host_images.get(h_name, (None, None))
            for w_name in watermarks:
                w_bin, _ = watermark_images.get(w_name, (None, None))
                if h_rgb is not None and w_bin is not None:
                    w_raw_rgb = load_watermark_image(w_name)
                    w_steps = preprocess_watermark(w_raw_rgb, return_steps=True)
                    vm.save_original_images(
                        h_rgb,
                        w_bin,
                        h_name,
                        w_name,
                        watermark_raw_rgb=w_raw_rgb,
                        watermark_padded=w_steps.get("padded"),
                    )

    checkpoint_file = None
    if checkpoint_path is not None:
        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_file = open(checkpoint_path, "w", encoding="utf-8")

    rows: List[Dict[str, Any]] = []

    def on_row(row: Dict[str, Any]) -> None:
        rows.append(row)
        if checkpoint_file is not None:
            checkpoint_file.write(json.dumps(row) + "\n")
            checkpoint_file.flush()
        if progress is not None:
            progress(len(rows), total, row)

    try:
        for host_name in hosts:
            host_rgb, host_error = host_images[host_name]
            for watermark_name in watermarks:
                watermark, watermark_error = watermark_images[watermark_name]
                load_error = host_error or watermark_error
                for channel in channels:
                    if load_error is not None:
                        if raise_on_error:
                            raise load_error
                        for sc in _scenarios(attacks, n_repeats, base_seed):
                            on_row(_failed_row(host_name, watermark_name, channel, delta,
                                               sc, "load", load_error))
                        continue
                    run_combination(
                        host_name, watermark_name, host_rgb, watermark, channel,
                        delta=delta, attacks=attacks, n_repeats=n_repeats,
                        base_seed=base_seed, include_rgb_metrics=include_rgb_metrics,
                        raise_on_error=raise_on_error, on_row=on_row, vm=vm,
                    )
    finally:
        if checkpoint_file is not None:
            checkpoint_file.close()

    if vm is not None:
        manifest = vm.build_manifest(rows)
        vm.generate_html_viewer(manifest)

    n_failed = sum(1 for row in rows if row["status"] != "success")
    if n_failed:
        logger.warning("run_all_experiments: %d dari %d skenario GAGAL.", n_failed, len(rows))
    return rows


# ===========================================================================
# CLI sederhana (main.py nantinya cukup memanggil run_all_experiments)
# ===========================================================================

def main(argv: Optional[Sequence[str]] = None) -> int:
    """Menjalankan eksperimen penuh dan mencetak ringkasan jumlah baris."""
    parser = argparse.ArgumentParser(description="Experiment runner watermarking DWT-DCT.")
    parser.add_argument("--repeats", type=int, default=DEFAULT_N_REPEATS,
                        help="ulangan serangan acak (default 1)")
    parser.add_argument("--seed", type=int, default=DEFAULT_BASE_SEED, help="seed awal (default 42)")
    parser.add_argument("--delta", type=float, default=float(config.QIM_DELTA),
                        help="quantization step QIM (default config.QIM_DELTA)")
    parser.add_argument("--checkpoint", default=None, help="berkas .jsonl untuk checkpoint")
    args = parser.parse_args(argv)

    start = time.perf_counter()
    rows = run_all_experiments(
        delta=args.delta, n_repeats=args.repeats, base_seed=args.seed,
        checkpoint_path=args.checkpoint,
    )
    n_failed = sum(1 for row in rows if row["status"] != "success")
    print(f"Baris hasil : {len(rows)} (diharapkan "
          f"{expected_row_count(n_repeats=args.repeats)})")
    print(f"Berhasil    : {len(rows) - n_failed}")
    print(f"Gagal       : {n_failed}")
    print(f"Waktu       : {time.perf_counter() - start:.1f} detik")
    if args.checkpoint:
        print(f"Checkpoint  : {args.checkpoint}")
    return 1 if n_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
