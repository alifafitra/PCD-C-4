"""Orkestrasi eksperimen watermarking: embedding, simulasi serangan, ekstraksi, dan evaluasi."""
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


# Konfigurasi Eksperimen
@dataclass(frozen=True)
class AttackSpec:
    name: str
    key: str
    function: Callable
    parameter: str
    values: tuple
    is_random: bool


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
    spec: Optional[AttackSpec]
    value: Any
    repeat: Optional[int]
    seed: Optional[int]


@dataclass
class EmbeddedChannel:
    """Hasil embedding satu channel; array dibuat read-only agar aman dipakai lintas skenario."""
    host_name: str
    watermark_name: str
    color_space: str
    channel: str
    delta: float
    watermark: np.ndarray
    host_rgb: np.ndarray
    original: np.ndarray
    watermarked: np.ndarray
    base_u8: np.ndarray


# Utilitas
def _color_space_of(channel: str) -> str:
    if channel in config.RGB_CHANNELS:
        return "RGB"
    if channel in config.YCBCR_CHANNELS:
        return "YCbCr"
    raise ValueError(f"Channel tidak dikenal: {channel!r}; pilih dari {config.ALL_CHANNELS}")


def derive_seed(base_seed: int, attack: str, parameter: Any, repeat: int) -> int:
    """Menurunkan seed deterministik menggunakan CRC32 dan SeedSequence agar konsisten lintas proses."""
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
    parts = [Path(host_name).stem, Path(watermark_name).stem, _color_space_of(channel), channel]
    if sc.spec is None:
        parts.append("no_attack")
    else:
        parts += [sc.spec.key, format(sc.value, "g")]
        if sc.repeat is not None and sc.repeat > 0:
            parts.append(f"r{sc.repeat:02d}")
    return "_".join(parts)


def _blank_row(host_name, watermark_name, channel, delta, sc: Scenario) -> Dict[str, Any]:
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
    coefficients = extract_dct_coefficients(channel_u8)
    recovered, _ = extract_watermark_qim(coefficients, watermark_shape, delta)
    return recovered


def _assemble_rgb(emb: EmbeddedChannel) -> np.ndarray:
    """Merakit citra RGB uint8 utuh dengan channel pembawa yang telah di-watermark."""
    if emb.color_space == "RGB":
        parts = list(split_rgb(emb.host_rgb))
        parts[config.RGB_CHANNELS.index(emb.channel)] = emb.base_u8
        return merge_rgb(*parts)
    parts = list(split_ycbcr(rgb_to_ycbcr(emb.host_rgb)))
    parts[config.YCBCR_CHANNELS.index(emb.channel)] = emb.watermarked
    return ycbcr_to_rgb_uint8(merge_ycbcr(*parts))


# Embedding
def embed_channel(
    host_name: str,
    watermark_name: str,
    host_rgb: np.ndarray,
    watermark: np.ndarray,
    channel: str,
    delta: float,
) -> EmbeddedChannel:
    """Menjalankan embedding DWT-DCT + QIM pada satu channel host."""
    color_space = _color_space_of(channel)
    original = get_six_channels(host_rgb)[channel]
    coefficients, context = prepare_embedding_coefficients(original)
    modified, _ = embed_watermark_qim(coefficients, watermark, delta)
    watermarked = reconstruct_from_embedding_coefficients(context, modified)
    base_u8 = np.clip(np.rint(watermarked), 0, 255).astype(np.uint8)
    for arr in (original, watermarked, base_u8):
        arr.flags.writeable = False
    return EmbeddedChannel(
        host_name=host_name, watermark_name=watermark_name, color_space=color_space,
        channel=channel, delta=float(delta), watermark=watermark, host_rgb=host_rgb,
        original=original, watermarked=watermarked, base_u8=base_u8,
    )


# Skenario Eksperimen
def run_no_attack_experiment(
    emb: EmbeddedChannel,
    include_rgb_metrics: bool = True,
    raise_on_error: bool = False,
    vm: Optional[Any] = None,
) -> Dict[str, Any]:
    """Menjalankan evaluasi imperceptibility dan robustness pada kondisi tanpa serangan."""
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
    """Menjalankan simulasi serangan, ekstraksi blind, dan evaluasi robustness."""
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


# Orkestrasi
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
    """Menjalankan seluruh skenario (No Attack dan serangan) untuk satu kombinasi host, watermark, dan channel."""
    _color_space_of(channel)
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
    per_channel = 1 + sum(
        len(spec.values) * (n_repeats if spec.is_random else 1) for spec in attacks
    )
    return len(list(hosts)) * len(list(watermarks)) * len(list(channels)) * per_channel


def _load_all(names: Sequence[str], loader, preprocessor) -> Dict[str, tuple]:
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
    """Menjalankan seluruh eksperimen untuk semua kombinasi host, watermark, channel, dan skenario serangan."""
    hosts = _check_unique(hosts, "hosts")
    watermarks = _check_unique(watermarks, "watermarks")
    channels = _check_unique(channels, "channels")
    for ch in channels:
        _color_space_of(ch)
    attacks = list(attacks)
    keys = [spec.key for spec in attacks]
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


# CLI
def main(argv: Optional[Sequence[str]] = None) -> int:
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
