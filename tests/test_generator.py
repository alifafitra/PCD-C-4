"""
test_report_generator.py - Tes untuk modules/report_generator.py (Package 04, Tahap 4).

Menjalankan (dari folder root proyek):
    python -m pytest tests/test_report_generator.py

PENTING: seluruh data di berkas ini adalah DATA DUMMY buatan tes untuk menguji fungsi
Report Generator. BUKAN hasil penelitian.

Kelompok tes:
    1. Membaca hasil (prepare)     4. Grafik
    2. Penyimpanan CSV             5. Seluruh laporan, konsistensi, ringkasan teks
    3. Tabel ringkasan             6. Independensi modul; integrasi dengan runner (opsional)
"""
import ast
import copy
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import config  # noqa: E402
from modules import report_generator as rg  # noqa: E402

ATTACKS = (
    ("Gaussian Noise", (0.001, 0.005, 0.01, 0.02), 3),
    ("Salt and Pepper", (0.01, 0.03, 0.05, 0.10), 3),
    ("JPEG Compression", (90, 70, 50, 30), 1),
    ("Median Filtering", (3, 5, 7), 1),
)
ROW_KEYS = (
    "experiment_id", "host_image", "watermark_image", "color_space", "channel",
    "condition", "attack_type", "attack_parameter", "repeat", "seed", "qim_delta",
    "PSNR_channel", "SSIM_channel", "PSNR_rgb", "SSIM_rgb", "NCC", "BER",
    "PSNR_attack", "SSIM_attack", "status", "error_stage", "error_message", "duration_s",
)


def _row(host, wm, channel, condition, attack=None, param=None, repeat=None, **metrics):
    row = {k: None for k in ROW_KEYS}
    row.update(
        host_image=host, watermark_image=wm, channel=channel,
        color_space="RGB" if channel in config.RGB_CHANNELS else "YCbCr",
        condition=condition, attack_type=attack, attack_parameter=param, repeat=repeat,
        seed=None if repeat is None else 2**32 - 1 - repeat, qim_delta=30.0,
        status="success", duration_s=0.1,
    )
    row["experiment_id"] = f"{host}_{wm}_{channel}_{attack}_{param}_{repeat}_{condition}"
    row.update(metrics)
    return row


def make_rows(host="h1.png", wm="w1.png", offset=0.0):
    """Data dummy: 6 channel x (1 No Attack + serangan). Nilai deterministik."""
    rows = []
    for ci, ch in enumerate(config.ALL_CHANNELS):
        rows.append(_row(host, wm, ch, "No Attack", PSNR_channel=50.0 + ci + offset,
                         SSIM_channel=0.99 + ci / 1000.0, PSNR_rgb=55.0 + ci, SSIM_rgb=0.999,
                         NCC=1.0, BER=0.0))
        for name, values, repeats in ATTACKS:
            for pi, value in enumerate(values):
                for r in range(repeats):
                    rows.append(_row(
                        host, wm, ch, "With Attack", name, value, r if repeats > 1 else None,
                        NCC=round(0.9 - 0.1 * pi - 0.01 * ci - 0.001 * r + offset / 100, 6),
                        BER=round(0.05 + 0.1 * pi + 0.01 * ci + 0.001 * r, 6),
                        PSNR_attack=30.0 - pi, SSIM_attack=0.9 - 0.01 * pi))
    return rows


@pytest.fixture
def rows():
    return make_rows()


@pytest.fixture
def df(rows):
    return rg.prepare_results_dataframe(rows)


# ===========================================================================
# 1. prepare_results_dataframe
# ===========================================================================

class TestPrepare:
    def test_jumlah_dan_kolom(self, rows, df):
        assert len(rows) == 6 * (1 + 4 * 3 + 4 * 3 + 4 + 3)   # sanity data dummy
        assert len(df) == len(rows)
        for column in rg.REQUIRED_COLUMNS:
            assert column in df.columns

    def test_input_tidak_diubah(self, rows):
        before = copy.deepcopy(rows)
        rg.prepare_results_dataframe(rows)
        assert rows == before

    def test_nilai_metrik_tidak_berubah(self, rows, df):
        for original, (_, got) in zip(rows, df.iterrows()):
            for metric in ("NCC", "BER", "PSNR_channel"):
                if original[metric] is None:
                    assert math.isnan(got[metric])
                else:
                    assert got[metric] == original[metric]

    def test_tipe_data(self, df):
        assert str(df["repeat"].dtype) == "Int64" and str(df["seed"].dtype) == "Int64"
        assert df["attack_parameter"].dtype == np.float64
        assert df["NCC"].dtype == np.float64

    def test_seed_besar_tetap_tepat(self, rows, df):
        seeds = df["seed"].dropna()
        assert (2**32 - 1) in set(int(s) for s in seeds)

    def test_baris_gagal_dipertahankan(self, rows):
        rows[3] = _row("h1.png", "w1.png", "R", "With Attack", "Gaussian Noise", 0.005, 0,
                       status="failed", error_stage="attack", error_message="ValueError: x")
        out = rg.prepare_results_dataframe(rows)
        assert len(out) == len(rows)
        assert (out["status"] == "failed").sum() == 1
        assert out.loc[3, "error_message"] == "ValueError: x"

    def test_dari_dataframe_csv_dan_jsonl(self, rows, tmp_path):
        base = rg.prepare_results_dataframe(rows)
        csv = rg.save_results_csv(base, tmp_path / "a.csv")
        from_csv = rg.prepare_results_dataframe(csv)
        assert len(from_csv) == len(base)
        assert np.allclose(from_csv["NCC"], base["NCC"], equal_nan=True)
        import json
        jl = tmp_path / "a.jsonl"
        jl.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        from_jsonl = rg.prepare_results_dataframe(jl)
        assert len(from_jsonl) == len(rows)
        assert np.allclose(from_jsonl["BER"], base["BER"], equal_nan=True)

    def test_kosong_ditolak(self):
        with pytest.raises(ValueError, match="kosong"):
            rg.prepare_results_dataframe([])

    def test_kolom_wajib_hilang(self, rows):
        bad = pd.DataFrame(rows).drop(columns=["NCC"])
        with pytest.raises(ValueError, match="NCC"):
            rg.prepare_results_dataframe(bad)

    def test_condition_tidak_dikenal(self, rows):
        rows[0]["condition"] = "Maybe"
        with pytest.raises(ValueError, match="condition"):
            rg.prepare_results_dataframe(rows)

    def test_channel_tidak_dikenal(self, rows):
        rows[0]["channel"] = "X"
        with pytest.raises(ValueError, match="Channel"):
            rg.prepare_results_dataframe(rows)

    def test_with_attack_tanpa_parameter(self, rows):
        idx = next(i for i, r in enumerate(rows) if r["condition"] == "With Attack")
        rows[idx]["attack_parameter"] = None
        with pytest.raises(ValueError, match="attack_parameter"):
            rg.prepare_results_dataframe(rows)

    def test_status_kosong_ditolak(self, rows):
        rows[0]["status"] = None
        with pytest.raises(ValueError, match="status"):
            rg.prepare_results_dataframe(rows)

    def test_experiment_id_ganda_diperingatkan_tidak_dihapus(self, rows):
        rows[1]["experiment_id"] = rows[0]["experiment_id"]
        with pytest.warns(rg.ReportDataWarning, match="ganda"):
            out = rg.prepare_results_dataframe(rows)
        assert len(out) == len(rows)

    def test_nama_kolom_lama_dipetakan(self, rows):
        legacy = pd.DataFrame(rows).rename(columns={"PSNR_channel": "PSNR"})
        with pytest.warns(rg.ReportDataWarning, match="PSNR"):
            out = rg.prepare_results_dataframe(legacy)
        assert "PSNR_channel" in out.columns

    def test_ncc_nan_pada_baris_sukses_diperingatkan(self, rows):
        rows[0]["NCC"] = float("nan")
        with pytest.warns(rg.ReportDataWarning, match="NCC"):
            rg.prepare_results_dataframe(rows)

    def test_color_space_tidak_cocok_diperingatkan_tidak_diubah(self, rows):
        rows[0]["color_space"] = "YCbCr"
        with pytest.warns(rg.ReportDataWarning, match="color_space"):
            out = rg.prepare_results_dataframe(rows)
        assert out.loc[0, "color_space"] == "YCbCr"

    def test_sumber_bukan_didukung(self):
        with pytest.raises(TypeError):
            rg.prepare_results_dataframe(12345)
        with pytest.raises(FileNotFoundError):
            rg.prepare_results_dataframe("tidak_ada.csv")


# ===========================================================================
# 2. save_results_csv
# ===========================================================================

class TestCsv:
    def test_semua_baris_tersimpan(self, df, tmp_path):
        path = rg.save_results_csv(df, tmp_path / "sub" / "dir" / "r.csv")
        assert path.is_file()
        assert len(pd.read_csv(path)) == len(df)

    def test_gagal_tersimpan_metrik_kosong_bukan_nol(self, rows, tmp_path):
        rows[5] = _row("h1.png", "w1.png", "G", "With Attack", "JPEG Compression", 90,
                       status="failed", error_stage="extraction", error_message="boom, koma")
        out = rg.prepare_results_dataframe(rows)
        back = pd.read_csv(rg.save_results_csv(out, tmp_path / "r.csv"))
        failed = back[back["status"] == "failed"]
        assert len(failed) == 1
        assert failed[["NCC", "BER", "PSNR_channel", "SSIM_channel"]].isna().all(axis=None)
        assert failed.iloc[0]["error_message"] == "boom, koma"
        assert failed.iloc[0]["error_stage"] == "extraction"
        raw = (tmp_path / "r.csv").read_text(encoding="utf-8").splitlines()
        assert all(not line.endswith(",0") for line in raw[1:] if "failed" in line)

    def test_nilai_sama_setelah_dibaca_ulang(self, df, tmp_path):
        back = pd.read_csv(rg.save_results_csv(df, tmp_path / "r.csv"))
        for column in ("NCC", "BER", "PSNR_channel", "SSIM_channel", "attack_parameter"):
            assert np.array_equal(back[column].to_numpy(float), df[column].to_numpy(float),
                                  equal_nan=True)
        assert list(back["experiment_id"]) == list(df["experiment_id"])
        assert list(back["seed"].dropna().astype("int64")) == list(df["seed"].dropna().astype("int64"))

    def test_inf_dan_nan(self, rows, tmp_path):
        rows[0]["PSNR_channel"] = float("inf")
        rows[1]["NCC"] = float("nan")
        with pytest.warns(rg.ReportDataWarning):
            out = rg.prepare_results_dataframe(rows)
        raw = rg.save_results_csv(out, tmp_path / "r.csv")
        back = pd.read_csv(raw)
        assert np.isinf(back.loc[0, "PSNR_channel"])
        assert math.isnan(back.loc[1, "NCC"])

    def test_kolom_identitas_ada(self, df, tmp_path):
        back = pd.read_csv(rg.save_results_csv(df, tmp_path / "r.csv"))
        for c in ("experiment_id", "seed", "repeat", "qim_delta", "error_message", "attack_parameter"):
            assert c in back.columns


# ===========================================================================
# 3. Tabel ringkasan
# ===========================================================================

class TestTables:
    def test_no_attack_enam_channel_dan_nilai(self, rows, df):
        t = rg.generate_summary_tables(df)["no_attack"]
        assert list(t["channel"]) == list(config.ALL_CHANNELS)
        for ci, ch in enumerate(config.ALL_CHANNELS):
            r = t[t["channel"] == ch].iloc[0]
            assert r["PSNR_channel"] == pytest.approx(50.0 + ci)
            assert r["NCC"] == 1.0 and r["BER"] == 0.0 and r["status"] == "success"
            assert r["n_rows"] == 1 and r["n_success"] == 1

    def test_with_attack_agregasi_ulangan(self, rows, df):
        t = rg.generate_summary_tables(df)["with_attack"]
        sel = t[(t["channel"] == "R") & (t["attack_type"] == "Gaussian Noise")
                & (t["attack_parameter"] == 0.005)].iloc[0]
        raw = [r["NCC"] for r in rows if r["channel"] == "R" and r["attack_type"] == "Gaussian Noise"
               and r["attack_parameter"] == 0.005]
        assert sel["n_rows"] == 3 and sel["NCC_n_valid"] == 3
        assert sel["NCC_mean"] == pytest.approx(np.mean(raw))
        assert sel["NCC_std"] == pytest.approx(np.std(raw, ddof=1))
        assert sel["NCC_min"] == min(raw) and sel["NCC_max"] == max(raw)

    def test_deterministik_std_kosong_bukan_nol(self, df):
        t = rg.generate_summary_tables(df)["with_attack"]
        jpeg = t[t["attack_type"] == "JPEG Compression"]
        assert jpeg["NCC_std"].isna().all()
        assert (jpeg["n_rows"] == 1).all()

    def test_empat_serangan_enam_channel(self, df):
        t = rg.generate_summary_tables(df)["with_attack"]
        assert set(t["attack_type"]) == {a[0] for a in ATTACKS}
        assert t["channel"].nunique() == 6
        assert len(t) == 6 * (4 + 4 + 4 + 3)

    def test_urutan_jpeg_menurun(self, df):
        t = rg.generate_summary_tables(df)["with_attack"]
        q = t[(t["attack_type"] == "JPEG Compression") & (t["channel"] == "R")]["attack_parameter"]
        assert list(q) == [90.0, 70.0, 50.0, 30.0]

    def test_gagal_tidak_masuk_agregasi_tapi_dihitung(self, rows):
        target = [i for i, r in enumerate(rows) if r["channel"] == "R"
                  and r["attack_type"] == "Gaussian Noise" and r["attack_parameter"] == 0.005]
        rows[target[0]] = {**rows[target[0]], "status": "failed", "NCC": None, "BER": None,
                           "error_stage": "attack", "error_message": "x"}
        df = rg.prepare_results_dataframe(rows)
        t = rg.generate_summary_tables(df)["with_attack"]
        sel = t[(t["channel"] == "R") & (t["attack_type"] == "Gaussian Noise")
                & (t["attack_parameter"] == 0.005)].iloc[0]
        valid = [rows[i]["NCC"] for i in target[1:]]
        assert sel["n_rows"] == 3 and sel["n_success"] == 2 and sel["n_failed"] == 1
        assert sel["NCC_mean"] == pytest.approx(np.mean(valid))
        assert sel["status"].startswith("partial")

    def test_seluruh_gagal_hasil_nan_bukan_nol(self, rows):
        for r in rows:
            if r["channel"] == "Cb" and r["condition"] == "No Attack":
                r.update(status="failed", PSNR_channel=None, SSIM_channel=None,
                         NCC=None, BER=None, error_stage="embedding", error_message="e")
        df = rg.prepare_results_dataframe(rows)
        t = rg.generate_summary_tables(df)["no_attack"]
        cb = t[t["channel"] == "Cb"].iloc[0]
        assert cb["status"] == "failed" and cb["n_success"] == 0
        assert math.isnan(cb["PSNR_channel"]) and math.isnan(cb["NCC"])

    def test_ncc_nan_dikeluarkan_dan_dihitung(self, rows):
        idx = [i for i, r in enumerate(rows) if r["channel"] == "G"
               and r["attack_type"] == "Salt and Pepper" and r["attack_parameter"] == 0.01]
        rows[idx[0]]["NCC"] = float("nan")
        with pytest.warns(rg.ReportDataWarning):
            df = rg.prepare_results_dataframe(rows)
        t = rg.generate_summary_tables(df)["with_attack"]
        sel = t[(t["channel"] == "G") & (t["attack_type"] == "Salt and Pepper")
                & (t["attack_parameter"] == 0.01)].iloc[0]
        assert sel["NCC_n_nan"] == 1 and sel["NCC_n_valid"] == 2
        assert sel["NCC_mean"] == pytest.approx(np.mean([rows[i]["NCC"] for i in idx[1:]]))

    def test_psnr_inf_tidak_dirata_ratakan(self, rows):
        rows[0]["PSNR_channel"] = float("inf")
        df = rg.prepare_results_dataframe(rows)
        t = rg.generate_summary_tables(df)["no_attack"]
        first = t[t["channel"] == rows[0]["channel"]].iloc[0]
        assert math.isnan(first["PSNR_channel"]) and first["PSNR_channel_n_inf"] == 1

    def test_host_berbeda_tidak_digabung(self):
        both = make_rows("h1.png", "w1.png") + make_rows("h2.png", "w1.png", offset=5.0)
        df = rg.prepare_results_dataframe(both)
        t = rg.generate_summary_tables(df)
        assert len(t["no_attack"]) == 12
        r = t["no_attack"]
        h1 = r[(r["host_image"] == "h1.png") & (r["channel"] == "R")].iloc[0]["PSNR_channel"]
        h2 = r[(r["host_image"] == "h2.png") & (r["channel"] == "R")].iloc[0]["PSNR_channel"]
        assert h2 - h1 == pytest.approx(5.0)

    def test_qim_delta_berbeda_tidak_digabung(self):
        a, b = make_rows(), make_rows()
        for r in b:
            r["qim_delta"] = 50.0
            r["experiment_id"] += "_d50"
        t = rg.generate_summary_tables(rg.prepare_results_dataframe(a + b))["no_attack"]
        assert len(t) == 12 and set(t["qim_delta"]) == {30.0, 50.0}

    def test_by_attack_bobot_parameter_sama(self, df):
        tabs = rg.generate_summary_tables(df)
        wa, ba = tabs["with_attack"], tabs["by_attack"]
        sel = wa[(wa["channel"] == "B") & (wa["attack_type"] == "Gaussian Noise")]
        row = ba[(ba["channel"] == "B") & (ba["attack_type"] == "Gaussian Noise")].iloc[0]
        assert row["NCC_mean_of_params"] == pytest.approx(sel["NCC_mean"].mean())
        assert row["NCC_min_of_params"] == pytest.approx(sel["NCC_mean"].min())
        assert row["n_parameters"] == 4 and row["NCC_n_params_valid"] == 4

    def test_jumlah_baris_konsisten(self, rows, df):
        t = rg.generate_summary_tables(df)
        assert int(t["no_attack"]["n_rows"].sum()) == sum(r["condition"] == "No Attack" for r in rows)
        assert int(t["with_attack"]["n_rows"].sum()) == sum(r["condition"] == "With Attack" for r in rows)

    def test_tanpa_with_attack(self, rows):
        only = [r for r in rows if r["condition"] == "No Attack"]
        t = rg.generate_summary_tables(rg.prepare_results_dataframe(only))
        assert t["with_attack"].empty and t["by_attack"].empty and len(t["no_attack"]) == 6


# ===========================================================================
# 4. Grafik
# ===========================================================================

def _is_png(path):
    return Path(path).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


class TestPlots:
    def test_semua_grafik_dibuat(self, df, tmp_path):
        t = rg.generate_summary_tables(df)
        for func, name in ((rg.plot_psnr_comparison, "psnr_comparison.png"),
                           (rg.plot_ssim_comparison, "ssim_comparison.png")):
            [p] = func(t["no_attack"], tmp_path)
            assert p.name == name and p.stat().st_size > 5000 and _is_png(p)
        for func, name in ((rg.plot_ncc_attack_comparison, "ncc_attack_comparison.png"),
                           (rg.plot_ber_attack_comparison, "ber_attack_comparison.png")):
            [p] = func(t["with_attack"], tmp_path)
            assert p.name == name and p.stat().st_size > 5000 and _is_png(p)

    def test_batang_psnr_isi_dan_label(self, df):
        t = rg.generate_summary_tables(df)["no_attack"]
        key = rg._unique_sets(t)[0]
        fig = rg._build_bar_figure(t, key, "PSNR_channel", "Judul", "PSNR (dB)", 2, None)
        ax = fig.axes[0]
        assert ax.get_ylabel() == "PSNR (dB)" and ax.get_xlabel().startswith("Channel")
        heights = [p.get_y() + p.get_height() for p in ax.patches]
        assert heights == pytest.approx([50.0 + i for i in range(6)])
        assert [l.get_text().split("\n")[0] for l in ax.get_xticklabels()] == list(config.ALL_CHANNELS)
        assert "tidak dimulai dari 0" in ax.get_xlabel()

    def test_batang_channel_gagal_tanpa_batang(self, rows):
        for r in rows:
            if r["channel"] == "Cr" and r["condition"] == "No Attack":
                r.update(status="failed", PSNR_channel=None, SSIM_channel=None, NCC=None, BER=None)
        t = rg.generate_summary_tables(rg.prepare_results_dataframe(rows))["no_attack"]
        fig = rg._build_bar_figure(t, rg._unique_sets(t)[0], "PSNR_channel", "J", "dB", 2, None)
        ax = fig.axes[0]
        assert len(ax.patches) == 5
        assert any("tidak ada" in txt.get_text() for txt in ax.texts)

    def test_batang_inf_dianotasi(self, rows):
        rows[0]["PSNR_channel"] = float("inf")
        t = rg.generate_summary_tables(rg.prepare_results_dataframe(rows))["no_attack"]
        fig = rg._build_bar_figure(t, rg._unique_sets(t)[0], "PSNR_channel", "J", "dB", 2, None)
        assert any(txt.get_text().startswith("inf") for txt in fig.axes[0].texts)
        assert len(fig.axes[0].patches) == 5

    def test_ssim_batas_atas_tidak_melebihi_satu(self, rows):
        for r in rows:
            if r["condition"] == "No Attack":
                r["SSIM_channel"] = 0.9999
        t = rg.generate_summary_tables(rg.prepare_results_dataframe(rows))["no_attack"]
        fig = rg._build_bar_figure(t, rg._unique_sets(t)[0], "SSIM_channel", "J", "SSIM", 4, 1.002)
        assert fig.axes[0].get_ylim()[1] <= 1.002 + 1e-12

    def test_panel_per_serangan_sumbu_x_asli(self, df):
        t = rg.generate_summary_tables(df)["with_attack"]
        fig = rg._build_attack_figure(t, rg._unique_sets(t)[0], "NCC", "J", "NCC")
        axes = [a for a in fig.axes if a.get_visible() and a.lines]
        assert len(axes) == 4
        by_title = {a.get_title().split("  ")[0]: a for a in axes}
        labels = lambda a: [x.get_text() for x in a.get_xticklabels()]
        assert labels(by_title["Gaussian Noise"]) == ["0.001", "0.005", "0.01", "0.02"]
        assert labels(by_title["Salt and Pepper"]) == ["0.01", "0.03", "0.05", "0.1"]
        assert labels(by_title["JPEG Compression"]) == ["90", "70", "50", "30"]
        assert labels(by_title["Median Filtering"]) == ["3", "5", "7"]
        assert by_title["Gaussian Noise"].get_xlabel() == "variance"
        assert by_title["Median Filtering"].get_xlabel() == "kernel size"
        for a in axes:      # 6 channel per panel (garis data, bukan garis acuan)
            data_lines = [l for l in a.lines if l.get_label() in config.ALL_CHANNELS]
            assert len(data_lines) == 6
            assert a.get_ylabel() in ("NCC", "")

    def test_nilai_garis_sama_dengan_tabel(self, df):
        t = rg.generate_summary_tables(df)["with_attack"]
        fig = rg._build_attack_figure(t, rg._unique_sets(t)[0], "BER", "J", "BER")
        ax = next(a for a in fig.axes if a.get_title().startswith("JPEG"))
        line = next(l for l in ax.lines if l.get_label() == "Cb")
        expected = t[(t["attack_type"] == "JPEG Compression") & (t["channel"] == "Cb")]["BER_mean"]
        assert list(line.get_ydata()) == pytest.approx(list(expected))

    def test_gagal_tidak_digambar_sebagai_nol(self, rows):
        for r in rows:
            if (r["channel"] == "Y" and r["attack_type"] == "JPEG Compression"
                    and r["attack_parameter"] == 50):
                r.update(status="failed", NCC=None, BER=None, PSNR_attack=None, SSIM_attack=None)
        t = rg.generate_summary_tables(rg.prepare_results_dataframe(rows))["with_attack"]
        fig = rg._build_attack_figure(t, rg._unique_sets(t)[0], "NCC", "J", "NCC")
        ax = next(a for a in fig.axes if a.get_title().startswith("JPEG"))
        line = next(l for l in ax.lines if l.get_label() == "Y")
        y = list(line.get_ydata())
        assert math.isnan(y[2]) and not any(v == 0 for v in y if not math.isnan(v))

    def test_beberapa_set_menghasilkan_file_terpisah(self, tmp_path):
        both = make_rows("h1.png", "w1.png") + make_rows("h2.png", "w1.png")
        t = rg.generate_summary_tables(rg.prepare_results_dataframe(both))
        paths = rg.plot_ncc_attack_comparison(t["with_attack"], tmp_path)
        assert len(paths) == 2 and len({p.name for p in paths}) == 2
        assert all("h1" in p.name or "h2" in p.name for p in paths)

    def test_tanpa_data_memberi_peringatan(self, tmp_path):
        empty = rg.generate_summary_tables(
            rg.prepare_results_dataframe([r for r in make_rows() if r["condition"] == "No Attack"])
        )["with_attack"]
        with pytest.warns(rg.ReportDataWarning):
            assert rg.plot_ncc_attack_comparison(empty, tmp_path) == []


# ===========================================================================
# 5. Seluruh laporan
# ===========================================================================

class TestAllReports:
    def test_semua_keluaran_dan_struktur(self, rows, tmp_path):
        rep = rg.generate_all_reports(rows, tmp_path / "out")
        for key in ("results_csv", "summary_no_attack", "summary_with_attack",
                    "summary_by_attack", "summary_text"):
            assert Path(rep[key]).is_file()
        assert Path(rep["results_csv"]).parent == tmp_path / "out" / "metrics"
        for paths in rep["figures"].values():
            assert len(paths) == 1 and Path(paths[0]).parent == tmp_path / "out" / "figures"
        assert rep["n_rows"] == len(rows) and rep["n_failed"] == 0

    def test_output_default_memakai_config(self, rows, tmp_path, monkeypatch):
        monkeypatch.setattr(config, "OUTPUT_METRICS_DIR", tmp_path / "m")
        monkeypatch.setattr(config, "OUTPUT_FIGURES_DIR", tmp_path / "f")
        rep = rg.generate_all_reports(rows)
        assert Path(rep["results_csv"]).parent == tmp_path / "m"
        assert Path(rep["figures"]["psnr"][0]).parent == tmp_path / "f"

    def test_konsistensi_csv_tabel(self, rows, tmp_path):
        rep = rg.generate_all_reports(rows, tmp_path)
        raw = pd.read_csv(rep["results_csv"])
        no = pd.read_csv(rep["summary_no_attack"])
        wa = pd.read_csv(rep["summary_with_attack"])
        assert len(raw) == len(rows)
        assert no["n_rows"].sum() + wa["n_rows"].sum() == len(raw)
        r_raw = raw[(raw["condition"] == "No Attack") & (raw["channel"] == "Y")].iloc[0]
        r_tab = no[no["channel"] == "Y"].iloc[0]
        assert r_raw["PSNR_channel"] == pytest.approx(r_tab["PSNR_channel"])

    def test_dengan_kegagalan(self, rows, tmp_path):
        rows[10] = {**rows[10], "status": "failed", "NCC": None, "BER": None,
                    "PSNR_attack": None, "SSIM_attack": None,
                    "error_stage": "extraction", "error_message": "gagal"}
        rep = rg.generate_all_reports(rows, tmp_path)
        assert rep["n_failed"] == 1 and rep["n_success"] == len(rows) - 1
        text = Path(rep["summary_text"]).read_text(encoding="utf-8")
        assert "Gagal / tidak sukses : 1" in text and "extraction=1" in text
        raw = pd.read_csv(rep["results_csv"])
        assert len(raw) == len(rows) and (raw["status"] == "failed").sum() == 1

    def test_peringatan_dikembalikan(self, rows, tmp_path):
        rows[1]["experiment_id"] = rows[0]["experiment_id"]
        rep = rg.generate_all_reports(rows, tmp_path)
        assert any("ganda" in w for w in rep["warnings"])

    def test_ringkasan_teks_netral_dan_terpisah(self, rows, tmp_path):
        text = Path(rg.generate_all_reports(rows, tmp_path)["summary_text"]).read_text("utf-8")
        assert "IMPERCEPTIBILITY" in text and "ROBUSTNESS" in text
        assert "(seri)" in text                       # NCC=1 / BER=0 seri pada semua channel
        assert "terbaik secara keseluruhan" in text   # hanya muncul dalam kalimat larangan
        assert "dinyatakan terbaik secara keseluruhan dari satu" in text
        assert "channel terbaik" not in text.lower()

    def test_ringkasan_selisih_kecil_ditandai(self, rows, tmp_path):
        for r in rows:
            if r["condition"] == "No Attack":
                r["PSNR_channel"] = 53.0 + 0.1 * config.ALL_CHANNELS.index(r["channel"])
        text = Path(rg.generate_all_reports(rows, tmp_path)["summary_text"]).read_text("utf-8")
        assert "selisih kecil" in text

    def test_cli_dari_csv(self, rows, tmp_path, capsys):
        base = rg.prepare_results_dataframe(rows)
        src = rg.save_results_csv(base, tmp_path / "in.csv")
        assert rg.main(["--input", str(src), "--output-dir", str(tmp_path / "o")]) == 0
        assert "Baris:" in capsys.readouterr().out
        assert (tmp_path / "o" / "figures" / "ncc_attack_comparison.png").is_file()

    def test_data_asli_dataframe_tidak_diubah(self, df, tmp_path):
        before = df.copy(deep=True)
        rg.generate_all_reports(df, tmp_path)
        pd.testing.assert_frame_equal(df, before)


# ===========================================================================
# 6. Independensi modul dan integrasi opsional
# ===========================================================================

class TestIntegration:
    def test_tidak_mengimpor_modul_komputasi(self):
        tree = ast.parse(Path(rg.__file__).read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported |= {a.name for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                imported.add(node.module or "")
        forbidden = {"modules.experiment_runner", "modules.evaluation", "modules.attack_simulation",
                     "modules.hybrid_dwt_dct", "modules.qim_embedding", "modules.qim_extraction",
                     "skimage", "skimage.metrics", "cv2", "pywt", "PIL"}
        assert not (imported & forbidden)

    def test_dengan_hasil_runner_asli(self, tmp_path):
        pytest.importorskip("pywt")
        pytest.importorskip("skimage")
        from modules import experiment_runner as er
        results = er.run_all_experiments(channels=("R", "Cb"), n_repeats=1)
        assert len(results) == er.expected_row_count(channels=("R", "Cb"), n_repeats=1)
        rep = rg.generate_all_reports(results, tmp_path)
        assert rep["n_rows"] == len(results)
        assert rep["n_failed"] == sum(r["status"] != "success" for r in results)
        assert len(pd.read_csv(rep["results_csv"])) == len(results)