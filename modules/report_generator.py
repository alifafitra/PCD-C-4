"""
report_generator.py - Pembuat laporan hasil eksperimen (Package 04, Tahap 4).

Modul ini HANYA mengolah dan menyajikan hasil Experiment Runner (list[dict] dengan kunci
ROW_KEYS). Modul ini TIDAK menjalankan embedding, extraction, serangan, ataupun
perhitungan PSNR/SSIM/NCC/BER, dan TIDAK mengimpor experiment_runner, evaluation, maupun
attack_simulation (sehingga dapat berjalan tanpa PyWavelets/scikit-image).

KELUARAN (default: config.OUTPUT_METRICS_DIR dan config.OUTPUT_FIGURES_DIR)
    metrics/experiment_results.csv   data mentah, SEMUA baris (termasuk yang gagal)
    metrics/summary_no_attack.csv    satu baris per (host, watermark, delta, channel)
    metrics/summary_with_attack.csv  per (..., channel, serangan, parameter): mean/std/min/max/n
    metrics/summary_by_attack.csv    per (..., channel, serangan): ringkasan lintas parameter
    metrics/experiment_summary.txt   ringkasan deskriptif
    figures/psnr_comparison.png, ssim_comparison.png,
    figures/ncc_attack_comparison.png, ber_attack_comparison.png

ATURAN DATA
    * Baris gagal (status != "success") tetap ada di CSV mentah dan dihitung di ringkasan
      jumlah, tetapi TIDAK ikut agregasi maupun grafik.
    * Metrik kosong (None/NaN) tidak pernah diganti 0. NCC = NaN pada baris sukses berarti
      korelasi tidak terdefinisi: dikeluarkan dari rata-rata dan dihitung di kolom *_n_nan.
    * PSNR = inf tidak dirata-rata dan tidak digambar sebagai angka (diberi anotasi "inf");
      jumlahnya ada di kolom *_n_inf. Nilai inf di CSV mentah tidak diubah.
    * Host, watermark, dan qim_delta yang berbeda TIDAK pernah digabung: setiap kombinasi
      ("set") punya baris tabel sendiri dan satu set grafik sendiri.
    * Ulangan (serangan acak) dirata-rata di dalam kelompok yang sama
      (set, channel, serangan, parameter); std memakai ddof=1 (kosong bila n < 2).
    * Parameter serangan berbeda skala, maka grafik NCC/BER memakai satu panel per serangan
      dengan sumbu X kategorikal (nilai parameter asli), tidak pernah satu sumbu numerik.

Menjalankan dari berkas hasil (tanpa menjalankan ulang eksperimen):
    python -m modules.report_generator --input outputs/metrics/run.jsonl
    python -m modules.report_generator --input outputs/metrics/experiment_results.csv
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import re
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

import config

__all__ = [
    "ReportDataWarning",
    "prepare_results_dataframe",
    "save_results_csv",
    "generate_summary_tables",
    "plot_psnr_comparison",
    "plot_ssim_comparison",
    "plot_ncc_attack_comparison",
    "plot_ber_attack_comparison",
    "generate_experiment_summary",
    "generate_all_reports",
]

logger = logging.getLogger(__name__)


class ReportDataWarning(UserWarning):
    """Peringatan tentang data hasil eksperimen yang tidak biasa (data TIDAK diubah)."""


# ===========================================================================
# Konstanta
# ===========================================================================

CONDITION_NO_ATTACK = "No Attack"
CONDITION_WITH_ATTACK = "With Attack"

CHANNEL_ORDER: Tuple[str, ...] = tuple(config.ALL_CHANNELS)           # R G B Y Cb Cr
COLOR_SPACE_OF = {**{c: "RGB" for c in config.RGB_CHANNELS},
                  **{c: "YCbCr" for c in config.YCBCR_CHANNELS}}

ATTACK_ORDER = ("Gaussian Noise", "Salt and Pepper", "JPEG Compression", "Median Filtering")
# JPEG: quality kecil = serangan lebih berat, maka sumbu X diurutkan 90 -> 30.
DESCENDING_PARAMETER_ATTACKS = frozenset({"JPEG Compression"})
PARAMETER_LABEL = {
    "Gaussian Noise": "variance",
    "Salt and Pepper": "amount",
    "JPEG Compression": "quality (kiri = ringan, kanan = berat)",
    "Median Filtering": "kernel size",
}

SET_KEYS = ["host_image", "watermark_image", "qim_delta"]    # kombinasi yang tidak boleh digabung

REQUIRED_COLUMNS = (
    "host_image", "watermark_image", "color_space", "channel", "condition",
    "attack_type", "attack_parameter", "PSNR_channel", "SSIM_channel", "NCC", "BER", "status",
)
OPTIONAL_COLUMNS = (
    "experiment_id", "repeat", "seed", "qim_delta", "PSNR_rgb", "SSIM_rgb",
    "PSNR_attack", "SSIM_attack", "error_stage", "error_message", "duration_s",
)
COLUMN_ORDER = (
    "experiment_id", "host_image", "watermark_image", "color_space", "channel", "condition",
    "attack_type", "attack_parameter", "repeat", "seed", "qim_delta",
    "PSNR_channel", "SSIM_channel", "PSNR_rgb", "SSIM_rgb", "NCC", "BER",
    "PSNR_attack", "SSIM_attack", "status", "error_stage", "error_message", "duration_s",
)
LEGACY_ALIASES = {"PSNR": "PSNR_channel", "SSIM": "SSIM_channel"}   # nama kolom lama
METRIC_COLUMNS = ("PSNR_channel", "SSIM_channel", "PSNR_rgb", "SSIM_rgb",
                  "NCC", "BER", "PSNR_attack", "SSIM_attack")
FLOAT_COLUMNS = METRIC_COLUMNS + ("attack_parameter", "qim_delta", "duration_s")
INT_COLUMNS = ("repeat", "seed")
STATUS_SUCCESS = "success"

# Ambang DESKRIPTIF untuk kalimat "selisih kecil" pada ringkasan teks (bukan uji statistik).
PSNR_SMALL_DIFF_DB = 0.5
SSIM_SMALL_DIFF = 0.001
NCC_SMALL_DIFF = 0.05
BER_SMALL_DIFF = 0.02
TIE_TOLERANCE = 1e-9

CSV_NAME = "experiment_results.csv"
SUMMARY_NO_ATTACK_NAME = "summary_no_attack.csv"
SUMMARY_WITH_ATTACK_NAME = "summary_with_attack.csv"
SUMMARY_BY_ATTACK_NAME = "summary_by_attack.csv"
SUMMARY_TEXT_NAME = "experiment_summary.txt"

CHANNEL_STYLE = {   # warna + marker + garis: tetap terbaca dalam cetak hitam-putih
    "R": ("#d62728", "o", "-"), "G": ("#2ca02c", "s", "-"), "B": ("#1f77b4", "^", "-"),
    "Y": ("#4d4d4d", "D", "--"), "Cb": ("#17a2b8", "v", "--"), "Cr": ("#c2185b", "P", "--"),
}
_DEFAULT_STYLE = ("#8c564b", "x", ":")


# ===========================================================================
# Pembantu umum
# ===========================================================================

def _warn(message: str) -> None:
    warnings.warn(message, ReportDataWarning, stacklevel=3)


def _g(value: Any) -> str:
    """Format angka ringkas (90.0 -> '90', 0.001 -> '0.001'); NaN/None -> 'n/a'."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    try:
        if pd.isna(value):
            return "n/a"
    except (TypeError, ValueError):
        pass
    return format(float(value), "g")


def _num(value: Any, digits: int) -> str:
    """Format desimal tetap; NaN -> 'n/a', inf -> 'inf'."""
    if value is None or pd.isna(value):
        return "n/a"
    value = float(value)
    if math.isinf(value):
        return "inf" if value > 0 else "-inf"
    return f"{value:.{digits}f}"


def _rank(values: pd.Series, order: Sequence[str]) -> pd.Series:
    position = {v: i for i, v in enumerate(order)}
    return values.map(lambda v: position.get(v, len(position)))


def _split_values(series: pd.Series) -> Tuple[pd.Series, int, int]:
    """(nilai finite, jumlah inf, jumlah NaN/None). Hanya nilai finite yang boleh dirata-rata."""
    s = pd.to_numeric(series, errors="coerce").astype("float64")
    is_inf = np.isinf(s)
    is_nan = s.isna()
    return s[~is_inf & ~is_nan], int(is_inf.sum()), int(is_nan.sum())


def _mean_or_nan(values: pd.Series) -> float:
    return float(values.mean()) if len(values) else float("nan")


def _std_or_nan(values: pd.Series) -> float:
    return float(values.std(ddof=1)) if len(values) > 1 else float("nan")


def _normalize_set(row: Iterable[Any]) -> Tuple[Any, ...]:
    return tuple(None if pd.isna(v) else v for v in row)


def _unique_sets(*tables: pd.DataFrame) -> List[Tuple[Any, ...]]:
    found: Dict[Tuple[Any, ...], None] = {}
    for table in tables:
        if table is None or table.empty:
            continue
        for row in table[SET_KEYS].itertuples(index=False, name=None):
            found.setdefault(_normalize_set(row), None)
    return sorted(found, key=lambda k: tuple("" if v is None else str(v) for v in k))


def _set_mask(table: pd.DataFrame, key: Tuple[Any, ...]) -> pd.Series:
    mask = pd.Series(True, index=table.index)
    for column, value in zip(SET_KEYS, key):
        mask &= table[column].isna() if value is None else (table[column] == value)
    return mask


def _set_label(key: Tuple[Any, ...]) -> str:
    host, watermark, delta = key
    return f"Host: {host} | Watermark: {watermark} | Δ (QIM) = {_g(delta)}"


def _set_suffix(key: Tuple[Any, ...], multiple: bool) -> str:
    if not multiple:
        return ""
    host, watermark, delta = key
    raw = f"{Path(str(host)).stem}_{Path(str(watermark)).stem}_d{_g(delta)}"
    return "_" + re.sub(r"[^A-Za-z0-9._-]+", "_", raw)


def _ordered_channels(present: Iterable[str]) -> List[str]:
    present = list(dict.fromkeys(present))
    known = [c for c in CHANNEL_ORDER if c in present]
    return known + [c for c in present if c not in CHANNEL_ORDER]


def _ordered_attacks(present: Iterable[str]) -> List[str]:
    present = list(dict.fromkeys(present))
    known = [a for a in ATTACK_ORDER if a in present]
    return known + sorted(a for a in present if a not in ATTACK_ORDER)


def _sort_table(table: pd.DataFrame, with_attack: bool) -> pd.DataFrame:
    """Urutan: set, (serangan, parameter), channel kanonik (R G B Y Cb Cr)."""
    if table.empty:
        return table.reset_index(drop=True)
    t = table.copy()
    t["_c"] = _rank(t["channel"], CHANNEL_ORDER)
    keys = SET_KEYS + ["_c"]
    if with_attack:
        t["_a"] = _rank(t["attack_type"], ATTACK_ORDER)
        # serangan tak dikenal diurutkan menurut nama, setelah empat serangan baku
        t["_n"] = t["attack_type"].where(t["_a"] >= len(ATTACK_ORDER), "")
        keys = SET_KEYS + ["_a", "_n"]
        if "attack_parameter" in t.columns:
            sign = t["attack_type"].map(
                lambda a: -1.0 if a in DESCENDING_PARAMETER_ATTACKS else 1.0)
            t["_p"] = t["attack_parameter"].astype("float64") * sign
            keys.append("_p")
        keys.append("_c")
    t = t.sort_values(keys, kind="stable", na_position="last")
    return t.drop(columns=[c for c in ("_c", "_a", "_p", "_n") if c in t]).reset_index(drop=True)


# ===========================================================================
# 1. prepare_results_dataframe
# ===========================================================================

def _read_results_file(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Berkas hasil eksperimen tidak ditemukan: {path}")
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in (".jsonl", ".json"):
        text = path.read_text(encoding="utf-8")
        if suffix == ".json":
            payload = json.loads(text)
            return pd.DataFrame(payload)
        return pd.DataFrame([json.loads(line) for line in text.splitlines() if line.strip()])
    raise ValueError(f"Format berkas tidak didukung: {path.suffix!r} (gunakan .csv, .jsonl, .json)")


def _to_dataframe(results: Any) -> pd.DataFrame:
    if isinstance(results, pd.DataFrame):
        return results.copy()
    if isinstance(results, (str, Path)):
        return _read_results_file(Path(results))
    try:
        return pd.DataFrame(list(results))
    except Exception as exc:
        raise TypeError("results harus list[dict], DataFrame, atau path .csv/.jsonl; "
                        f"diterima {type(results).__name__}") from exc


def _coerce_float(df: pd.DataFrame, column: str) -> None:
    original = df[column]
    converted = pd.to_numeric(original, errors="coerce")
    unreadable = converted.isna() & original.notna()
    if unreadable.any():
        _warn(f"Kolom {column!r}: {int(unreadable.sum())} nilai tidak dapat dibaca sebagai "
              "angka dan dijadikan kosong (NaN).")
    df[column] = converted.astype("float64")


def _coerce_int(df: pd.DataFrame, column: str) -> None:
    converted = pd.to_numeric(df[column], errors="coerce")
    non_integer = converted.notna() & (converted != converted.round())
    if non_integer.any():
        _warn(f"Kolom {column!r} berisi nilai bukan bilangan bulat; dibiarkan bertipe float.")
        df[column] = converted.astype("float64")
    else:
        df[column] = converted.astype("Int64")


def prepare_results_dataframe(results: Any) -> pd.DataFrame:
    """
    Mengubah hasil Experiment Runner menjadi DataFrame yang konsisten dan tervalidasi.

    Args:
        results: list[dict] dari run_all_experiments(), DataFrame, atau path berkas
                 .csv / .jsonl (checkpoint runner).

    Returns:
        DataFrame salinan (input tidak diubah) dengan kolom berurutan COLUMN_ORDER.
        Nilai metrik TIDAK diubah; hanya tipe data yang dirapikan (metrik float64,
        repeat/seed Int64, kosong tetap kosong).

    Raises:
        ValueError: data kosong, kolom wajib hilang, condition/channel tidak dikenal,
                    status kosong, atau baris With Attack tanpa jenis/parameter serangan.
        FileNotFoundError / TypeError: sumber data tidak valid.

    Warns (ReportDataWarning, data tidak diubah): kolom opsional hilang, nama kolom lama,
        experiment_id ganda, color_space tidak cocok dengan channel, status tidak dikenal,
        baris sukses dengan metrik inti kosong, baris gagal yang memuat metrik.
    """
    df = _to_dataframe(results)
    if df.empty:
        raise ValueError("Hasil eksperimen kosong: tidak ada baris untuk dilaporkan.")

    for old, new in LEGACY_ALIASES.items():
        if old in df.columns and new not in df.columns:
            _warn(f"Kolom lama {old!r} dibaca sebagai {new!r}.")
            df = df.rename(columns={old: new})

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan: {missing}. Kolom tersedia: "
                         f"{list(df.columns)}")
    absent_optional = [c for c in OPTIONAL_COLUMNS if c not in df.columns]
    if absent_optional:
        _warn(f"Kolom opsional tidak ada dan diisi kosong: {absent_optional}")
        for column in absent_optional:
            df[column] = np.nan if column in FLOAT_COLUMNS + INT_COLUMNS else None

    for column in FLOAT_COLUMNS:
        _coerce_float(df, column)
    for column in INT_COLUMNS:
        _coerce_int(df, column)
    df = df.reset_index(drop=True)

    # ---- validasi kategori (kesalahan fatal) ----
    if df["status"].isna().any():
        raise ValueError(f"Kolom status kosong pada {int(df['status'].isna().sum())} baris.")
    bad_condition = sorted(set(df["condition"].dropna()) - {CONDITION_NO_ATTACK, CONDITION_WITH_ATTACK})
    if bad_condition or df["condition"].isna().any():
        raise ValueError(f"condition harus {CONDITION_NO_ATTACK!r} atau {CONDITION_WITH_ATTACK!r}; "
                         f"ditemukan: {bad_condition or 'kosong'}")
    bad_channel = sorted(set(df["channel"].dropna()) - set(CHANNEL_ORDER))
    if bad_channel or df["channel"].isna().any():
        raise ValueError(f"Channel tidak dikenal: {bad_channel or 'kosong'}; "
                         f"pilih dari {list(CHANNEL_ORDER)}")
    with_attack = df["condition"] == CONDITION_WITH_ATTACK
    incomplete = with_attack & (df["attack_type"].isna() | df["attack_parameter"].isna())
    if incomplete.any():
        raise ValueError(f"{int(incomplete.sum())} baris With Attack tidak memiliki attack_type "
                         "atau attack_parameter.")

    # ---- pemeriksaan non-fatal (data tidak diubah) ----
    wrong_space = df["color_space"] != df["channel"].map(COLOR_SPACE_OF)
    if wrong_space.any():
        _warn(f"{int(wrong_space.sum())} baris memiliki color_space yang tidak cocok dengan channel.")
    stray_attack = (~with_attack) & df["attack_type"].notna()
    if stray_attack.any():
        _warn(f"{int(stray_attack.sum())} baris No Attack memiliki attack_type.")
    unknown_status = sorted(set(df["status"]) - {STATUS_SUCCESS, "failed"})
    if unknown_status:
        _warn(f"Status tidak dikenal {unknown_status}; diperlakukan sebagai TIDAK berhasil.")
    ids = df["experiment_id"].dropna()
    if ids.duplicated().any():
        _warn(f"experiment_id ganda pada {int(ids.duplicated().sum())} baris (baris tidak dihapus).")
    ok = df["status"] == STATUS_SUCCESS
    empty_core = ok & df[["NCC", "BER"]].isna().any(axis=1)
    if empty_core.any():
        _warn(f"{int(empty_core.sum())} baris berstatus success memiliki NCC/BER kosong "
              "(NCC NaN = korelasi tidak terdefinisi); dikeluarkan dari agregasi metrik itu.")
    empty_embed = ok & ~with_attack & df[["PSNR_channel", "SSIM_channel"]].isna().any(axis=1)
    if empty_embed.any():
        _warn(f"{int(empty_embed.sum())} baris No Attack sukses tanpa PSNR_channel/SSIM_channel.")
    failed_with_values = (~ok) & df[list(METRIC_COLUMNS)].notna().any(axis=1)
    if failed_with_values.any():
        _warn(f"{int(failed_with_values.sum())} baris tidak berhasil masih memuat nilai metrik; "
              "tetap dikeluarkan dari agregasi dan grafik.")

    ordered = [c for c in COLUMN_ORDER if c in df.columns]
    return df[ordered + [c for c in df.columns if c not in ordered]]


# ===========================================================================
# 2. save_results_csv
# ===========================================================================

def save_results_csv(df: pd.DataFrame, path: Union[str, Path]) -> Path:
    """
    Menyimpan SEMUA baris ke CSV (UTF-8). Nilai kosong ditulis kosong (bukan 0); float ditulis
    dengan presisi penuh; inf ditulis 'inf' dan dibaca kembali pandas sebagai inf.
    Catatan: NaN dan None sama-sama menjadi sel kosong; kolom status membedakan baris gagal.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, na_rep="", encoding="utf-8")
    return path


# ===========================================================================
# 3. Tabel ringkasan
# ===========================================================================

_NO_ATTACK_METRICS = ("PSNR_channel", "SSIM_channel", "PSNR_rgb", "SSIM_rgb", "NCC", "BER")


def _status_text(n_rows: int, n_success: int) -> str:
    if n_success == n_rows:
        return "success"
    if n_success == 0:
        return "failed"
    return f"partial ({n_success}/{n_rows} success)"


def _summarize_no_attack(df: pd.DataFrame) -> pd.DataFrame:
    keys = SET_KEYS + ["color_space", "channel"]
    columns = (keys + ["n_rows", "n_success", "status"] + list(_NO_ATTACK_METRICS)
               + ["PSNR_channel_n_inf", "PSNR_rgb_n_inf", "NCC_n_nan"])
    records = []
    subset = df[df["condition"] == CONDITION_NO_ATTACK]
    for group_key, group in subset.groupby(keys, dropna=False, sort=False):
        ok = group[group["status"] == STATUS_SUCCESS]
        record: Dict[str, Any] = dict(zip(keys, group_key))
        record.update(n_rows=len(group), n_success=len(ok),
                      status=_status_text(len(group), len(ok)))
        for metric in _NO_ATTACK_METRICS:
            valid, n_inf, n_nan = _split_values(ok[metric])
            record[metric] = _mean_or_nan(valid)
            if metric in ("PSNR_channel", "PSNR_rgb"):
                record[f"{metric}_n_inf"] = n_inf
            if metric == "NCC":
                record["NCC_n_nan"] = n_nan
        records.append(record)
    return _sort_table(pd.DataFrame(records, columns=columns), with_attack=False)


def _summarize_with_attack(df: pd.DataFrame) -> pd.DataFrame:
    keys = SET_KEYS + ["color_space", "channel", "attack_type", "attack_parameter"]
    columns = keys + ["n_rows", "n_success", "n_failed", "status"]
    for metric in ("NCC", "BER"):
        columns += [f"{metric}_mean", f"{metric}_std", f"{metric}_min", f"{metric}_max",
                    f"{metric}_n_valid", f"{metric}_n_nan"]
    columns += ["PSNR_attack_mean", "PSNR_attack_n_inf", "SSIM_attack_mean"]
    records = []
    subset = df[df["condition"] == CONDITION_WITH_ATTACK]
    for group_key, group in subset.groupby(keys, dropna=False, sort=False):
        ok = group[group["status"] == STATUS_SUCCESS]
        record: Dict[str, Any] = dict(zip(keys, group_key))
        record.update(n_rows=len(group), n_success=len(ok), n_failed=len(group) - len(ok),
                      status=_status_text(len(group), len(ok)))
        for metric in ("NCC", "BER"):
            valid, _, n_nan = _split_values(ok[metric])
            record.update({
                f"{metric}_mean": _mean_or_nan(valid), f"{metric}_std": _std_or_nan(valid),
                f"{metric}_min": float(valid.min()) if len(valid) else float("nan"),
                f"{metric}_max": float(valid.max()) if len(valid) else float("nan"),
                f"{metric}_n_valid": len(valid), f"{metric}_n_nan": n_nan,
            })
        valid, n_inf, _ = _split_values(ok["PSNR_attack"])
        record.update(PSNR_attack_mean=_mean_or_nan(valid), PSNR_attack_n_inf=n_inf)
        valid, _, _ = _split_values(ok["SSIM_attack"])
        record["SSIM_attack_mean"] = _mean_or_nan(valid)
        records.append(record)
    return _sort_table(pd.DataFrame(records, columns=columns), with_attack=True)


def _summarize_by_attack(with_attack: pd.DataFrame) -> pd.DataFrame:
    """Ringkasan lintas parameter: tiap parameter berbobot SAMA (rata-rata dari rata-rata)."""
    keys = SET_KEYS + ["color_space", "channel", "attack_type"]
    columns = keys + ["n_parameters", "n_success", "n_failed"]
    for metric in ("NCC", "BER"):
        columns += [f"{metric}_n_params_valid", f"{metric}_mean_of_params",
                    f"{metric}_median_of_params", f"{metric}_min_of_params",
                    f"{metric}_max_of_params"]
    records = []
    for group_key, group in with_attack.groupby(keys, dropna=False, sort=False):
        record: Dict[str, Any] = dict(zip(keys, group_key))
        record.update(n_parameters=len(group), n_success=int(group["n_success"].sum()),
                      n_failed=int(group["n_failed"].sum()))
        for metric in ("NCC", "BER"):
            values = group[f"{metric}_mean"].dropna()
            record.update({
                f"{metric}_n_params_valid": len(values),
                f"{metric}_mean_of_params": _mean_or_nan(values),
                f"{metric}_median_of_params": float(values.median()) if len(values) else float("nan"),
                f"{metric}_min_of_params": float(values.min()) if len(values) else float("nan"),
                f"{metric}_max_of_params": float(values.max()) if len(values) else float("nan"),
            })
        records.append(record)
    return _sort_table(pd.DataFrame(records, columns=columns), with_attack=True)


def generate_summary_tables(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    Tabel ringkasan dari DataFrame hasil prepare_results_dataframe().

    Returns dict:
        "no_attack"  : per (host, watermark, delta, channel). Metrik = rata-rata baris sukses
                       (default 1 baris per channel). PSNR_rgb/SSIM_rgb hanya tambahan.
        "with_attack": per (..., channel, attack_type, attack_parameter): mean/std/min/max/n
                       NCC dan BER atas ulangan; PSNR_attack/SSIM_attack hanya rata-rata.
        "by_attack"  : per (..., channel, attack_type): mean/median/min/max DARI rata-rata
                       per parameter (bobot parameter sama; bukan dari baris mentah).
    Baris gagal dihitung di n_rows/n_failed tetapi tidak masuk statistik metrik.
    """
    with_attack = _summarize_with_attack(df)
    return {
        "no_attack": _summarize_no_attack(df),
        "with_attack": with_attack,
        "by_attack": _summarize_by_attack(with_attack),
    }


# ===========================================================================
# 4. Grafik
# ===========================================================================

def _style(channel: str) -> Tuple[str, str, str]:
    return CHANNEL_STYLE.get(channel, _DEFAULT_STYLE)


def _set_title_lines(key: Tuple[Any, ...], n_excluded: int) -> str:
    line = _set_label(key)
    if n_excluded:
        line += f" | baris gagal dikecualikan: {n_excluded}"
    return line


def _build_bar_figure(table: pd.DataFrame, key: Tuple[Any, ...], metric: str, title: str,
                      ylabel: str, digits: int, y_cap: Optional[float]) -> Figure:
    """Grafik batang satu metrik No Attack per channel (satu set host/watermark/delta)."""
    t = table[_set_mask(table, key)]
    channels = _ordered_channels(t["channel"])
    by_channel = t.set_index("channel")
    values = [float(by_channel.loc[c, metric]) for c in channels]
    finite = [v for v in values if np.isfinite(v)]

    if finite:
        vmin, vmax = min(finite), max(finite)
        span = vmax - vmin
        margin = max(span * 0.6, 0.02 * abs(vmax), 1e-6)
        lo, hi = vmin - margin, vmax + margin * 0.7
        if y_cap is not None:
            hi = min(hi, y_cap)
    else:
        lo, hi = 0.0, 1.0

    fig = Figure(figsize=(9.5, 5.8), layout="constrained")
    ax = fig.subplots()
    inf_col = f"{metric}_n_inf"
    for i, channel in enumerate(channels):
        value = values[i]
        color = _style(channel)[0]
        if np.isfinite(value):
            ax.bar(i, value - lo, bottom=lo, color=color, width=0.65, edgecolor="black",
                   linewidth=0.6)
            ax.text(i, min(value + (hi - lo) * 0.015, hi), f"{value:.{digits}f}",
                    ha="center", va="bottom", fontsize=9)
        else:
            has_inf = inf_col in by_channel.columns and by_channel.loc[channel, inf_col] > 0
            label = "inf\n(tidak dirata-rata)" if has_inf else "tidak ada\ndata valid"
            ax.text(i, lo + (hi - lo) * 0.06, label, ha="center", va="bottom", fontsize=9,
                    color="#7f0000")
    ax.set_xticks(range(len(channels)))
    ax.set_xticklabels([f"{c}\n({COLOR_SPACE_OF.get(c, '?')})" for c in channels])
    if "R" in channels and "Y" in channels:      # pemisah RGB | YCbCr
        ax.axvline(channels.index("Y") - 0.5, color="gray", linestyle=":", linewidth=1)
    ax.set_ylim(lo, hi)
    ax.set_ylabel(ylabel)
    truncated = lo > 0
    ax.set_xlabel("Channel" + ("   |   catatan: sumbu Y tidak dimulai dari 0" if truncated else ""))
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    n_info = ", ".join(f"{c}={int(by_channel.loc[c, 'n_success'])}" for c in channels)
    n_excluded = int((t["n_rows"] - t["n_success"]).sum())
    ax.set_title(f"{title}\n{_set_title_lines(key, n_excluded)}\n"
                 f"n eksperimen sukses per channel: {n_info}", fontsize=10)
    return fig


def _save_figure(fig: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    return path


def _plot_bars(summary: pd.DataFrame, output_dir: Union[str, Path], filename: str, metric: str,
               title: str, ylabel: str, digits: int, y_cap: Optional[float]) -> List[Path]:
    if summary is None or summary.empty:
        _warn(f"Tidak ada data No Attack; grafik {filename} tidak dibuat.")
        return []
    sets = _unique_sets(summary)
    stem, ext = Path(filename).stem, Path(filename).suffix
    paths = []
    for key in sets:
        fig = _build_bar_figure(summary, key, metric, title, ylabel, digits, y_cap)
        path = Path(output_dir) / f"{stem}{_set_suffix(key, len(sets) > 1)}{ext}"
        paths.append(_save_figure(fig, path))
    return paths


def plot_psnr_comparison(summary_no_attack: pd.DataFrame, output_dir: Union[str, Path],
                         filename: str = "psnr_comparison.png") -> List[Path]:
    """Grafik 1: PSNR_channel No Attack per channel (satu file per set host/watermark/delta)."""
    return _plot_bars(summary_no_attack, output_dir, filename, "PSNR_channel",
                      "Perbandingan PSNR antar-channel (No Attack) - imperceptibility",
                      "PSNR (dB)", 2, None)


def plot_ssim_comparison(summary_no_attack: pd.DataFrame, output_dir: Union[str, Path],
                         filename: str = "ssim_comparison.png") -> List[Path]:
    """Grafik 2: SSIM_channel No Attack per channel."""
    return _plot_bars(summary_no_attack, output_dir, filename, "SSIM_channel",
                      "Perbandingan SSIM antar-channel (No Attack) - imperceptibility",
                      "SSIM", 4, 1.002)


def _x_labels(params: Sequence[float]) -> List[str]:
    return [format(float(p), "g") for p in params]


def _build_attack_figure(table: pd.DataFrame, key: Tuple[Any, ...], metric: str,
                         title: str, ylabel: str) -> Figure:
    """Satu panel per jenis serangan, sumbu X kategorikal berisi nilai parameter asli."""
    t = table[_set_mask(table, key)]
    attacks = _ordered_attacks(t["attack_type"])
    n_panels = len(attacks)
    ncols = 1 if n_panels == 1 else 2
    nrows = math.ceil(n_panels / ncols)
    mean_col, std_col = f"{metric}_mean", f"{metric}_std"

    stats = t[[mean_col, std_col]]
    low = (stats[mean_col] - stats[std_col].fillna(0)).min()
    high = (stats[mean_col] + stats[std_col].fillna(0)).max()
    if metric == "NCC":
        y_lo = max(-1.05, min(0.0, low if np.isfinite(low) else 0.0) - 0.05)
        y_hi = 1.05
        ref_value, ref_text = 0.0, "NCC = 0 (tanpa korelasi)"
    else:
        y_lo = -0.02
        y_hi = min(1.02, max(0.6, (high if np.isfinite(high) else 0.6) + 0.1))
        ref_value, ref_text = 0.5, "BER 0,5 (acuan ≈ acak)"

    fig = Figure(figsize=(7.2 * ncols, 4.7 * nrows + 1.4), layout="constrained")
    axes = fig.subplots(nrows, ncols, sharey=True, squeeze=False)
    handles: Dict[str, Any] = {}
    for idx, attack in enumerate(attacks):
        ax = axes[idx // ncols][idx % ncols]
        sub = t[t["attack_type"] == attack]
        grid = sub.set_index(["attack_parameter", "channel"])
        params = sorted(sub["attack_parameter"].unique(),
                        reverse=attack in DESCENDING_PARAMETER_ATTACKS)
        xs = np.arange(len(params))
        for channel in _ordered_channels(sub["channel"]):
            color, marker, linestyle = _style(channel)
            ys = np.array([grid[mean_col].get((p, channel), np.nan) for p in params], dtype=float)
            sd = np.array([grid[std_col].get((p, channel), np.nan) for p in params], dtype=float)
            line, = ax.plot(xs, ys, color=color, marker=marker, linestyle=linestyle,
                            linewidth=1.6, markersize=6, alpha=0.9, label=channel)
            handles.setdefault(channel, line)
            has_sd = np.isfinite(sd) & np.isfinite(ys)
            if has_sd.any():
                ax.errorbar(xs[has_sd], ys[has_sd], yerr=sd[has_sd], fmt="none", ecolor=color,
                            elinewidth=1, capsize=2.5, alpha=0.6)
        ax.axhline(ref_value, color="gray", linestyle=":", linewidth=1)
        ax.text(1.0, ref_value, ref_text, transform=ax.get_yaxis_transform(), ha="right",
                va="bottom", fontsize=8, color="gray",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 1})
        ax.set_xticks(xs)
        ax.set_xticklabels(_x_labels(params))
        ax.set_xlabel(PARAMETER_LABEL.get(attack, "parameter serangan"))
        ax.set_ylim(y_lo, y_hi)
        ax.grid(alpha=0.3)
        n_lo, n_hi = int(sub["n_success"].min()), int(sub["n_success"].max())
        n_text = f"n={n_lo}" if n_lo == n_hi else f"n={n_lo}-{n_hi}"
        err_text = ", error bar = ±1 std" if (sub[std_col].notna().any()) else ""
        ax.set_title(f"{attack}  ({n_text} per titik{err_text})", fontsize=10)
        if idx % ncols == 0:
            ax.set_ylabel(ylabel)
    for idx in range(n_panels, nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    n_excluded = int((t["n_rows"] - t["n_success"]).sum())
    fig.suptitle(f"{title}\n{_set_title_lines(key, n_excluded)}", fontsize=11)
    ordered = _ordered_channels(handles)
    fig.legend([handles[c] for c in ordered],
               [f"{c} ({COLOR_SPACE_OF.get(c, '?')})" for c in ordered],
               loc="outside lower center", ncol=min(6, len(ordered)), title="Channel")
    return fig


def _plot_attack(with_attack: pd.DataFrame, output_dir: Union[str, Path], filename: str,
                 metric: str, title: str, ylabel: str) -> List[Path]:
    if with_attack is None or with_attack.empty:
        _warn(f"Tidak ada data With Attack; grafik {filename} tidak dibuat.")
        return []
    sets = _unique_sets(with_attack)
    stem, ext = Path(filename).stem, Path(filename).suffix
    paths = []
    for key in sets:
        fig = _build_attack_figure(with_attack, key, metric, title, ylabel)
        path = Path(output_dir) / f"{stem}{_set_suffix(key, len(sets) > 1)}{ext}"
        paths.append(_save_figure(fig, path))
    return paths


def plot_ncc_attack_comparison(summary_with_attack: pd.DataFrame, output_dir: Union[str, Path],
                               filename: str = "ncc_attack_comparison.png") -> List[Path]:
    """Grafik 3: NCC (mean ± std) per serangan dan parameter; satu panel per serangan."""
    return _plot_attack(summary_with_attack, output_dir, filename, "NCC",
                        "Robustness: NCC terhadap serangan (NCC lebih tinggi = lebih baik)",
                        "NCC")


def plot_ber_attack_comparison(summary_with_attack: pd.DataFrame, output_dir: Union[str, Path],
                               filename: str = "ber_attack_comparison.png") -> List[Path]:
    """Grafik 4: BER (mean ± std) per serangan dan parameter; BER lebih rendah = lebih baik."""
    return _plot_attack(summary_with_attack, output_dir, filename, "BER",
                        "Robustness: BER terhadap serangan (BER lebih rendah = lebih baik)",
                        "BER (rasio bit salah)")


# ===========================================================================
# 5. Ringkasan teks
# ===========================================================================

def _best(series: pd.Series, mode: str) -> Tuple[List[str], float]:
    """Channel dengan nilai tertinggi/terendah (semua yang seri disertakan)."""
    s = series.dropna()
    s = s[np.isfinite(s.astype(float))]
    if s.empty:
        return [], float("nan")
    target = s.max() if mode == "max" else s.min()
    winners = [c for c, v in s.items() if abs(v - target) <= TIE_TOLERANCE]
    return _ordered_channels(winners), float(target)


def _best_text(series: pd.Series, mode: str, digits: int, unit: str = "") -> str:
    winners, value = _best(series, mode)
    if not winners:
        return "tidak ada data valid"
    tie = " (seri)" if len(winners) > 1 else ""
    return f"{', '.join(winners)}{tie} = {value:.{digits}f}{unit}"


def _spread_note(series: pd.Series, threshold: float, digits: int, unit: str = "") -> str:
    s = series.dropna()
    s = s[np.isfinite(s.astype(float))]
    if len(s) < 2:
        return "perbandingan tidak dapat dilakukan (kurang dari 2 channel bernilai valid)"
    spread = float(s.max() - s.min())
    if spread <= TIE_TOLERANCE:
        return "seluruh channel bernilai sama"
    note = f"selisih tertinggi-terendah antar-channel = {spread:.{digits}f}{unit}"
    if spread < threshold:
        note += (f" (< {threshold:g}{unit}: selisih kecil; jangan ditafsirkan sebagai keunggulan "
                 "tanpa analisis lebih lanjut)")
    return note


def _format_frame(frame: pd.DataFrame, formats: Dict[str, Any]) -> str:
    out = frame.copy()
    for column, formatter in formats.items():
        if column in out.columns:
            out[column] = out[column].map(formatter)
    return out.to_string(index=False)


def _matrix(sub: pd.DataFrame, metric: str, attack: str) -> pd.DataFrame:
    piv = sub.set_index(["channel", "attack_parameter"])[f"{metric}_mean"].unstack("attack_parameter")
    piv = piv.reindex([c for c in CHANNEL_ORDER if c in piv.index]
                      + [c for c in piv.index if c not in CHANNEL_ORDER])
    piv = piv.reindex(sorted(piv.columns, reverse=attack in DESCENDING_PARAMETER_ATTACKS), axis=1)
    piv.columns = [f"{PARAMETER_LABEL.get(attack, 'param').split(' ')[0]}={_g(c)}"
                   for c in piv.columns]
    piv.index.name = "channel"
    return piv.apply(lambda col: col.map(lambda v: _num(v, 4))).reset_index()


def generate_experiment_summary(df: pd.DataFrame,
                                tables: Optional[Dict[str, pd.DataFrame]] = None) -> str:
    """
    Ringkasan deskriptif (teks) dari DataFrame hasil prepare_results_dataframe().
    Imperceptibility (PSNR/SSIM) dan robustness (NCC/BER) dilaporkan terpisah; tidak ada
    skor gabungan dan tidak ada klaim "channel terbaik secara keseluruhan".
    """
    tables = tables or generate_summary_tables(df)
    no_att, with_att, by_att = tables["no_attack"], tables["with_attack"], tables["by_attack"]
    ok = df["status"] == STATUS_SUCCESS
    is_no = df["condition"] == CONDITION_NO_ATTACK
    L: List[str] = []
    add = L.append

    add("=" * 78)
    add("RINGKASAN HASIL EKSPERIMEN - WATERMARKING HYBRID DWT-DCT (RGB vs YCbCr)")
    add("=" * 78)
    add(f"Dibuat otomatis oleh report_generator.py pada {datetime.now():%Y-%m-%d %H:%M:%S}.")
    add("Ringkasan ini DESKRIPTIF dan hanya bersumber dari data eksperimen; tidak menggantikan")
    add("analisis ilmiah peneliti dan tidak memuat uji signifikansi statistik.")
    add("")

    # ---- 1. jumlah ----
    add("1. JUMLAH EKSPERIMEN")
    add("-" * 78)
    add(f"Total baris eksperimen : {len(df)}")
    add(f"  Berhasil             : {int(ok.sum())}")
    add(f"  Gagal / tidak sukses : {int((~ok).sum())}")
    add(f"  No Attack            : {int(is_no.sum())}")
    add(f"  With Attack          : {int((~is_no).sum())}")
    add("")
    per_channel = (df.assign(berhasil=ok.astype(int), gagal=(~ok).astype(int))
                   .groupby("channel").agg(total=("status", "size"), berhasil=("berhasil", "sum"),
                                           gagal=("gagal", "sum")))
    per_channel = per_channel.reindex(_ordered_channels(per_channel.index)).reset_index()
    per_channel.insert(1, "color_space", per_channel["channel"].map(COLOR_SPACE_OF))
    add("Jumlah eksperimen per channel:")
    add(per_channel.to_string(index=False))
    add("")
    attacks = df[~is_no]
    if len(attacks):
        per_attack = (attacks.assign(berhasil=ok[~is_no].astype(int), gagal=(~ok[~is_no]).astype(int))
                      .groupby("attack_type").agg(total=("status", "size"),
                                                  berhasil=("berhasil", "sum"),
                                                  gagal=("gagal", "sum")))
        per_attack = per_attack.reindex(_ordered_attacks(per_attack.index)).reset_index()
        add("Jumlah eksperimen per jenis serangan:")
        add(per_attack.to_string(index=False))
        add("")
    if (~ok).any():
        stages = df.loc[~ok, "error_stage"].fillna("(tidak dicatat)").value_counts()
        add("Eksperimen gagal per tahap: " + ", ".join(f"{k}={v}" for k, v in stages.items()))
        add("")
    add("Host image      : " + ", ".join(sorted(map(str, df["host_image"].unique()))))
    add("Watermark image : " + ", ".join(sorted(map(str, df["watermark_image"].unique()))))
    add("Nilai Δ (QIM)   : " + ", ".join(_g(v) for v in sorted(df["qim_delta"].dropna().unique()))
        if df["qim_delta"].notna().any() else "Nilai Δ (QIM)   : tidak tercatat")
    if len(with_att):
        for attack in _ordered_attacks(with_att["attack_type"]):
            n_rows = with_att.loc[with_att["attack_type"] == attack, "n_rows"]
            lo, hi = int(n_rows.min()), int(n_rows.max())
            add(f"Ulangan per kombinasi parameter - {attack}: " + (str(lo) if lo == hi else f"{lo}-{hi}"))
    add("")

    # ---- 2. metode ----
    add("2. METODE AGREGASI")
    add("-" * 78)
    add("* Hanya baris berstatus success yang dihitung; baris gagal tetap ada di CSV mentah.")
    add("* Ulangan dirata-rata per (host, watermark, Δ, channel, serangan, parameter); std")
    add("  memakai ddof=1 (kosong bila n < 2). Host, watermark, dan Δ yang berbeda tidak digabung.")
    add("* NCC/BER kosong atau NaN dan PSNR inf dikeluarkan dari rata-rata (jumlahnya dicatat di")
    add("  kolom *_n_nan / *_n_inf pada CSV ringkasan), tidak diganti 0.")
    add("* Ringkasan lintas parameter (summary_by_attack.csv) = statistik dari rata-rata per")
    add("  parameter dengan bobot tiap parameter sama, bukan dari baris mentah.")
    add("* Perbandingan antar-channel memakai PSNR_channel/SSIM_channel. PSNR_rgb/SSIM_rgb hanya")
    add("  tambahan: pada embedding RGB nilainya tampak lebih tinggi karena MSE terbagi tiga")
    add("  channel (artefak), sehingga tidak dipakai untuk membandingkan keenam channel.")
    add("")

    sets = _unique_sets(no_att, with_att)
    multi_no_attack = no_att["n_success"].gt(1).any() if len(no_att) else False

    # ---- 3 & 4. No Attack ----
    add("3. IMPERCEPTIBILITY - No Attack (PSNR dan SSIM channel pembawa)")
    add("-" * 78)
    if no_att.empty:
        add("Tidak ada baris No Attack.")
    for key in sets:
        sub = no_att[_set_mask(no_att, key)] if len(no_att) else no_att
        if sub.empty:
            continue
        add(f"[{_set_label(key)}]")
        view = sub[["color_space", "channel", "PSNR_channel", "SSIM_channel", "PSNR_rgb",
                    "SSIM_rgb", "status"]].rename(columns={"PSNR_rgb": "PSNR_rgb*",
                                                          "SSIM_rgb": "SSIM_rgb*"})
        add(_format_frame(view, {"PSNR_channel": lambda v: _num(v, 2),
                                 "SSIM_channel": lambda v: _num(v, 4),
                                 "PSNR_rgb*": lambda v: _num(v, 2),
                                 "SSIM_rgb*": lambda v: _num(v, 4)}))
        add("(* tambahan, lihat bagian 2)")
        psnr = sub.set_index("channel")["PSNR_channel"]
        ssim = sub.set_index("channel")["SSIM_channel"]
        add(f"- PSNR tertinggi : {_best_text(psnr, 'max', 2, ' dB')}")
        add(f"  PSNR terendah  : {_best_text(psnr, 'min', 2, ' dB')}")
        add(f"  {_spread_note(psnr, PSNR_SMALL_DIFF_DB, 2, ' dB')}")
        add(f"- SSIM tertinggi : {_best_text(ssim, 'max', 4)}")
        add(f"  SSIM terendah  : {_best_text(ssim, 'min', 4)}")
        add(f"  {_spread_note(ssim, SSIM_SMALL_DIFF, 4)}")
        n_inf = int(sub["PSNR_channel_n_inf"].sum())
        if n_inf:
            add(f"  Catatan: {n_inf} nilai PSNR_channel = inf tidak dirata-rata (tidak ada selisih "
                "antara channel asli dan watermarked).")
        add("")
    if multi_no_attack:
        add("Catatan: ada kelompok dengan lebih dari satu baris No Attack; yang ditampilkan")
        add("adalah rata-rata baris sukses (lihat kolom n_success pada summary_no_attack.csv).")
        add("")

    add("4. ROBUSTNESS - No Attack (ekstraksi tanpa serangan: NCC dan BER)")
    add("-" * 78)
    for key in sets:
        sub = no_att[_set_mask(no_att, key)] if len(no_att) else no_att
        if sub.empty:
            continue
        add(f"[{_set_label(key)}]")
        view = sub[["color_space", "channel", "NCC", "BER", "status"]]
        add(_format_frame(view, {"NCC": lambda v: _num(v, 4), "BER": lambda v: _num(v, 4)}))
        ncc = sub.set_index("channel")["NCC"]
        ber = sub.set_index("channel")["BER"]
        add(f"- NCC tertinggi : {_best_text(ncc, 'max', 4)}")
        add(f"- BER terendah  : {_best_text(ber, 'min', 4)}")
        w_ncc, _ = _best(ncc, "max")
        w_ber, _ = _best(ber, "min")
        n_valid = int(ncc.notna().sum())
        if n_valid >= 2 and len(w_ncc) == n_valid and len(w_ber) == int(ber.notna().sum()):
            add("  Seluruh channel seri pada kondisi tanpa serangan: perbedaan channel tidak dapat")
            add("  dibedakan dari NCC/BER No Attack; perbandingan robustness ada di bagian 5.")
        add("")

    # ---- 5. With Attack ----
    add("5. ROBUSTNESS - With Attack (NCC dan BER, rata-rata atas ulangan)")
    add("-" * 78)
    add("NCC lebih tinggi = watermark lebih mirip aslinya; BER lebih rendah = lebih sedikit bit salah.")
    add("Nilai di bawah adalah RATA-RATA; std, min, max, dan n ada di summary_with_attack.csv.")
    add("")
    if with_att.empty:
        add("Tidak ada baris With Attack.")
        add("")
    for key in sets:
        sub_set = with_att[_set_mask(with_att, key)] if len(with_att) else with_att
        if sub_set.empty:
            continue
        add(f"[{_set_label(key)}]")
        add("")
        for attack in _ordered_attacks(sub_set["attack_type"]):
            sub = sub_set[sub_set["attack_type"] == attack]
            n_lo, n_hi = int(sub["n_success"].min()), int(sub["n_success"].max())
            add(f"{attack}  (n sukses per titik: {n_lo if n_lo == n_hi else f'{n_lo}-{n_hi}'}; "
                f"gagal total: {int(sub['n_failed'].sum())})")
            add("  NCC rata-rata:")
            add("  " + _matrix(sub, "NCC", attack).to_string(index=False).replace("\n", "\n  "))
            add("  BER rata-rata:")
            add("  " + _matrix(sub, "BER", attack).to_string(index=False).replace("\n", "\n  "))
            ba = by_att[_set_mask(by_att, key) & (by_att["attack_type"] == attack)]
            if len(ba):
                ncc = ba.set_index("channel")["NCC_mean_of_params"]
                ber = ba.set_index("channel")["BER_mean_of_params"]
                add(f"  Rata-rata lintas parameter - NCC tertinggi: {_best_text(ncc, 'max', 4)}; "
                    f"{_spread_note(ncc, NCC_SMALL_DIFF, 4)}")
                add(f"  Rata-rata lintas parameter - BER terendah : {_best_text(ber, 'min', 4)}; "
                    f"{_spread_note(ber, BER_SMALL_DIFF, 4)}")
                valid_counts = ba["NCC_n_params_valid"].unique()
                if len(valid_counts) > 1 or int(valid_counts[0]) < int(ba["n_parameters"].max()):
                    add("  PERINGATAN: jumlah parameter bernilai valid berbeda antar-channel/tidak "
                        "lengkap; rata-rata lintas parameter tidak sepenuhnya sebanding.")
            add("")
    add("Catatan interpretasi: peringkat lintas parameter hanya ringkasan kasar. Bacalah tabel per")
    add("parameter dan grafik; satu channel tidak dinyatakan terbaik secara keseluruhan dari satu")
    add("metrik. Imperceptibility (PSNR/SSIM) dan robustness (NCC/BER) dinilai terpisah.")
    add("")

    # ---- 6. keterbatasan ----
    add("6. KETERBATASAN DAN CATATAN DATA")
    add("-" * 78)
    n_fail = int((~ok).sum())
    add(f"* Eksperimen gagal/tidak sukses: {n_fail} dari {len(df)}"
        + (" (dikeluarkan dari seluruh agregasi dan grafik)." if n_fail else "."))
    n_nan_ncc = int((ok & df["NCC"].isna()).sum())
    if n_nan_ncc:
        add(f"* NCC kosong/NaN pada {n_nan_ncc} baris sukses (korelasi tidak terdefinisi); "
            "dikeluarkan dari rata-rata NCC.")
    n_inf = int(np.isinf(df.loc[ok, ["PSNR_channel", "PSNR_rgb", "PSNR_attack"]].to_numpy(float)).sum())
    if n_inf:
        add(f"* Terdapat {n_inf} nilai PSNR = inf pada baris sukses; tidak dirata-rata.")
    n_hosts, n_marks = df["host_image"].nunique(), df["watermark_image"].nunique()
    add(f"* Data mencakup {n_hosts} host image dan {n_marks} watermark image"
        + ("; kesimpulan hanya berlaku untuk citra tersebut." if n_hosts * n_marks == 1 else
           "; setiap kombinasi dilaporkan terpisah."))
    add("* Tidak ada uji statistik; selisih kecil antar-channel belum tentu bermakna.")
    add("")
    return "\n".join(L)


# ===========================================================================
# 6. generate_all_reports
# ===========================================================================

def _resolve_dirs(output_dir: Optional[Union[str, Path]]) -> Tuple[Path, Path]:
    if output_dir is None:
        return Path(config.OUTPUT_METRICS_DIR), Path(config.OUTPUT_FIGURES_DIR)
    root = Path(output_dir)
    return root / "metrics", root / "figures"


def _check_consistency(df: pd.DataFrame, tables: Dict[str, pd.DataFrame], csv_path: Path) -> None:
    """Pemeriksaan internal: jumlah baris CSV, tabel, dan DataFrame harus sama."""
    n_no = int((df["condition"] == CONDITION_NO_ATTACK).sum())
    n_with = len(df) - n_no
    if int(tables["no_attack"]["n_rows"].sum()) != n_no:
        raise RuntimeError("Inkonsistensi: jumlah baris tabel No Attack tidak sama dengan data.")
    if int(tables["with_attack"]["n_rows"].sum()) != n_with:
        raise RuntimeError("Inkonsistensi: jumlah baris tabel With Attack tidak sama dengan data.")
    if len(pd.read_csv(csv_path)) != len(df):
        raise RuntimeError("Inkonsistensi: jumlah baris CSV mentah tidak sama dengan data.")


def generate_all_reports(results: Any, output_dir: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """
    Menjalankan seluruh pelaporan dari hasil Experiment Runner.

    Args:
        results   : list[dict] dari run_all_experiments(), DataFrame, atau path .csv/.jsonl.
        output_dir: folder induk; berkas ke <output_dir>/metrics dan <output_dir>/figures.
                    None -> config.OUTPUT_METRICS_DIR dan config.OUTPUT_FIGURES_DIR.

    Returns dict:
        results_csv, summary_no_attack, summary_with_attack, summary_by_attack, summary_text : Path
        figures : {"psnr": [Path], "ssim": [...], "ncc": [...], "ber": [...]}
        n_rows, n_success, n_failed : int
        warnings : list[str]  (peringatan data yang muncul selama pelaporan)
    """
    metrics_dir, figures_dir = _resolve_dirs(output_dir)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ReportDataWarning)
        df = prepare_results_dataframe(results)
        csv_path = save_results_csv(df, metrics_dir / CSV_NAME)
        tables = generate_summary_tables(df)
        _check_consistency(df, tables, csv_path)

        paths = {
            "summary_no_attack": metrics_dir / SUMMARY_NO_ATTACK_NAME,
            "summary_with_attack": metrics_dir / SUMMARY_WITH_ATTACK_NAME,
            "summary_by_attack": metrics_dir / SUMMARY_BY_ATTACK_NAME,
        }
        tables["no_attack"].to_csv(paths["summary_no_attack"], index=False, na_rep="")
        tables["with_attack"].to_csv(paths["summary_with_attack"], index=False, na_rep="")
        tables["by_attack"].to_csv(paths["summary_by_attack"], index=False, na_rep="")

        figures = {
            "psnr": plot_psnr_comparison(tables["no_attack"], figures_dir),
            "ssim": plot_ssim_comparison(tables["no_attack"], figures_dir),
            "ncc": plot_ncc_attack_comparison(tables["with_attack"], figures_dir),
            "ber": plot_ber_attack_comparison(tables["with_attack"], figures_dir),
        }
        text_path = metrics_dir / SUMMARY_TEXT_NAME
        text_path.write_text(generate_experiment_summary(df, tables), encoding="utf-8")

    messages = sorted({str(w.message) for w in caught if issubclass(w.category, ReportDataWarning)})
    for message in messages:
        logger.warning(message)
    n_success = int((df["status"] == STATUS_SUCCESS).sum())
    return {
        "results_csv": csv_path, **paths, "summary_text": text_path, "figures": figures,
        "n_rows": len(df), "n_success": n_success, "n_failed": len(df) - n_success,
        "warnings": messages,
    }


# ===========================================================================
# CLI
# ===========================================================================

def main(argv: Optional[Sequence[str]] = None) -> int:
    """Membuat laporan dari berkas hasil (.csv/.jsonl). TIDAK menjalankan eksperimen."""
    parser = argparse.ArgumentParser(description="Report generator watermarking DWT-DCT.")
    parser.add_argument("--input", required=True, help="berkas hasil .csv atau .jsonl")
    parser.add_argument("--output-dir", default=None,
                        help="folder induk output (default: lokasi pada config.py)")
    args = parser.parse_args(argv)
    report = generate_all_reports(args.input, args.output_dir)
    print(f"Baris: {report['n_rows']} (berhasil {report['n_success']}, gagal {report['n_failed']})")
    for name in ("results_csv", "summary_no_attack", "summary_with_attack", "summary_by_attack",
                 "summary_text"):
        print(f"{name:20s}: {report[name]}")
    for name, paths in report["figures"].items():
        for path in paths:
            print(f"figure {name:13s}: {path}")
    for message in report["warnings"]:
        print(f"PERINGATAN: {message}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())