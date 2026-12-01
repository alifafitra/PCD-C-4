"""
test_experiment_runner.py - Tes untuk modules/experiment_runner.py (Package 04, Tahap 3).

Menjalankan (dari folder root proyek):
    python -m pytest tests/test_experiment_runner.py
    pytest tests/test_experiment_runner.py      # root proyek ditambahkan ke sys.path di bawah

Kelompok tes:
    1. Satu eksperimen No Attack          5. Seluruh skenario (96 / 528 baris)
    2. Satu eksperimen With Attack        6. Seed, reprodusibilitas
    3. Empat jenis serangan               7. Kegagalan dan validasi argumen
    4. Enam channel                       8. Checkpoint, pemeriksaan oracle terpisah

Nilai pembanding dihitung ulang di dalam tes dengan numpy / fungsi paket lain dan TIDAK
bergantung pada fungsi evaluation.py atau runner (kecuali yang memang diuji).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import config  # noqa: E402
from modules import experiment_runner as er  # noqa: E402
from modules.attack_simulation import (  # noqa: E402
    gaussian_noise, jpeg_compression, median_filtering, salt_and_pepper,
)
from modules.color_conversion import get_six_channels  # noqa: E402
from modules.hybrid_dwt_dct import (  # noqa: E402
    extract_dct_coefficients, prepare_embedding_coefficients,
    reconstruct_from_embedding_coefficients,
)
from modules.image_loader import load_host_image, load_watermark_image  # noqa: E402
from modules.preprocessing import preprocess_host, preprocess_watermark  # noqa: E402
from modules.qim_embedding import embed_watermark_qim  # noqa: E402
from modules.qim_extraction import extract_watermark_qim  # noqa: E402
from modules.watermark_statistics import compute_extraction_statistics  # noqa: E402

HOST = "4.2.03.png"
WATERMARK = "logo.png"
DELTA = float(config.QIM_DELTA)
ALL_CHANNELS = tuple(config.ALL_CHANNELS)


# ---------------------------------------------------------------------------
# Bantu
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def data():
    host = preprocess_host(load_host_image(HOST))
    wm = preprocess_watermark(load_watermark_image(WATERMARK))
    return host, wm


def _one_value_grid():
    """Grid kecil: tiap serangan hanya nilai pertamanya (4 kondisi, 1 ulangan)."""
    return tuple(
        er.AttackSpec(s.name, s.key, s.function, s.parameter, s.values[:1], s.is_random)
        for s in er.DEFAULT_ATTACK_GRID
    )


def _independent_pipeline(host, wm, channel):
    """Embedding memakai fungsi Package 02-03 langsung (tanpa runner)."""
    original = get_six_channels(host)[channel]
    coefficients, context = prepare_embedding_coefficients(original)
    modified, _ = embed_watermark_qim(coefficients, wm, DELTA)
    watermarked = reconstruct_from_embedding_coefficients(context, modified)
    base = np.clip(np.rint(watermarked), 0, 255).astype(np.uint8)
    return original, watermarked, base


def _psnr_numpy(a, b):
    mse = np.mean((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2)
    return float(10 * np.log10(255.0 ** 2 / mse))


def _extract_independent(channel_u8, shape):
    recovered, _ = extract_watermark_qim(extract_dct_coefficients(channel_u8), shape, DELTA)
    return recovered


@pytest.fixture(scope="module")
def rows_54():
    """Run penuh 6 channel x 9 kondisi (1 ulangan) = 54 baris; dipakai banyak tes."""
    return er.run_all_experiments(n_repeats=1)


rows_96 = rows_54  # alias kompatibilitas


# ===========================================================================
# 1. Satu eksperimen No Attack
# ===========================================================================

def test_no_attack_satu_baris(data):
    host, wm = data
    rows = er.run_combination(HOST, WATERMARK, host, wm, "R", attacks=())
    assert len(rows) == 1
    row = rows[0]
    assert row["status"] == "success" and row["error_stage"] is None
    assert row["condition"] == "No Attack"
    assert (row["host_image"], row["watermark_image"]) == (HOST, WATERMARK)
    assert (row["color_space"], row["channel"]) == ("RGB", "R")
    assert row["attack_type"] is None and row["attack_parameter"] is None
    assert row["seed"] is None and row["qim_delta"] == DELTA
    assert row["experiment_id"] == "4.2.03_logo_RGB_R_no_attack"
    assert set(row) == set(er.ROW_KEYS)

    original, watermarked, base = _independent_pipeline(host, wm, "R")
    # objek pembanding: channel asli <-> channel watermarked (float64), dihitung ulang
    assert row["PSNR_channel"] == pytest.approx(_psnr_numpy(original, watermarked), abs=1e-9)
    assert row["BER"] == 0.0 and row["NCC"] == pytest.approx(1.0, abs=1e-12)
    # kolom pasca-serangan tidak dihitung pada No Attack
    assert row["PSNR_attack"] is None and row["SSIM_attack"] is None
    assert row["PSNR_rgb"] is not None and row["SSIM_rgb"] is not None
    assert row["duration_s"] >= 0


def test_no_attack_tanpa_metrik_rgb(data):
    host, wm = data
    row = er.run_combination(HOST, WATERMARK, host, wm, "Y", attacks=(),
                             include_rgb_metrics=False)[0]
    assert row["PSNR_rgb"] is None and row["SSIM_rgb"] is None
    assert row["PSNR_channel"] is not None


# ===========================================================================
# 2. Satu eksperimen With Attack
# ===========================================================================

def test_with_attack_satu_baris(data):
    host, wm = data
    spec = er.AttackSpec("JPEG Compression", "jpeg", jpeg_compression, "quality", (70,), False)
    rows = er.run_combination(HOST, WATERMARK, host, wm, "G", attacks=(spec,))
    assert [r["condition"] for r in rows] == ["No Attack", "With Attack"]
    row = rows[1]
    assert row["status"] == "success"
    assert row["attack_type"] == "JPEG Compression" and row["attack_parameter"] == 70
    assert row["seed"] is None and row["repeat"] is None
    assert row["experiment_id"] == "4.2.03_logo_RGB_G_jpeg_70"

    original, _, base = _independent_pipeline(host, wm, "G")
    attacked = jpeg_compression(base, quality=70)
    recovered = _extract_independent(attacked, wm.shape)
    # NCC/BER: watermark asli <-> hasil ekstraksi dari citra terserang
    assert row["BER"] == pytest.approx(float(np.mean(recovered != wm)), abs=1e-15)
    assert row["NCC"] == pytest.approx(
        np.corrcoef(wm.ravel().astype(float), recovered.ravel().astype(float))[0, 1], abs=1e-12)
    # PSNR_attack: host asli <-> terserang (mengukur total distorsi embedding + attack)
    assert row["PSNR_attack"] == pytest.approx(_psnr_numpy(original, attacked), abs=1e-9)
    # metrik embedding tidak diulang pada baris serangan
    for key in ("PSNR_channel", "SSIM_channel", "PSNR_rgb", "SSIM_rgb"):
        assert row[key] is None


def test_run_attack_experiment_menolak_no_attack(data):
    host, wm = data
    emb = er.embed_channel(HOST, WATERMARK, host, wm, "R", DELTA)
    with pytest.raises(ValueError):
        er.run_attack_experiment(emb, er.Scenario(None, None, None, None))


# ===========================================================================
# 3. Empat jenis serangan
# ===========================================================================

def test_empat_serangan_dapat_dipanggil(data):
    host, wm = data
    rows = er.run_combination(HOST, WATERMARK, host, wm, "R",
                              attacks=_one_value_grid(), n_repeats=1)
    assert len(rows) == 5
    assert [r["attack_type"] for r in rows] == [
        None, "Gaussian Noise", "Salt and Pepper", "JPEG Compression", "Median Filtering"]
    assert all(r["status"] == "success" for r in rows)
    random_rows = [r for r in rows if r["attack_type"] in ("Gaussian Noise", "Salt and Pepper")]
    assert all(isinstance(r["seed"], int) and r["repeat"] == 0 for r in random_rows)


def test_parameter_grid_sesuai_rancangan():
    grid = {s.key: (s.parameter, s.values, s.is_random) for s in er.DEFAULT_ATTACK_GRID}
    assert grid["gaussian"] == ("variance", (0.001, 0.005), True)
    assert grid["saltpepper"] == ("amount", (0.01, 0.03), True)
    assert grid["jpeg"] == ("quality", (50, 20), False)
    assert grid["median"] == ("kernel_size", (3, 5), False)
    fungsi = {s.key: s.function for s in er.DEFAULT_ATTACK_GRID}
    assert fungsi == {"gaussian": gaussian_noise, "saltpepper": salt_and_pepper,
                      "jpeg": jpeg_compression, "median": median_filtering}


def test_experiment_id_repeat_pertama_tanpa_suffix_dan_tetap_unik():
    spec = er.AttackSpec(
        "Gaussian Noise", "gaussian", gaussian_noise, "variance", (0.001,), True
    )
    scenarios = list(er._scenarios((spec,), n_repeats=3, base_seed=42))
    ids = [er._experiment_id("4.2.03.png", "logo.png", "R", sc) for sc in scenarios]
    assert ids[1:] == [
        "4.2.03_logo_RGB_R_gaussian_0.001",
        "4.2.03_logo_RGB_R_gaussian_0.001_r01",
        "4.2.03_logo_RGB_R_gaussian_0.001_r02",
    ]
    assert len(set(ids)) == len(ids)


# ===========================================================================
# 4. Enam channel
# ===========================================================================

def test_enam_channel_tanpa_pencampuran(data):
    host, wm = data
    rows = er.run_all_experiments(attacks=(), n_repeats=1)
    assert [r["channel"] for r in rows] == list(ALL_CHANNELS)
    assert [r["color_space"] for r in rows] == ["RGB"] * 3 + ["YCbCr"] * 3
    assert len({r["experiment_id"] for r in rows}) == 6
    assert all(r["status"] == "success" and r["BER"] == 0.0 for r in rows)
    for r in rows:
        original, watermarked, _ = _independent_pipeline(host, wm, r["channel"])
        assert r["PSNR_channel"] == pytest.approx(_psnr_numpy(original, watermarked), abs=1e-9)
    # PSNR_channel tiap channel ~47 dB pada Delta=60 (rentang kasar; bukan hasil penelitian final)
    assert all(44 < r["PSNR_channel"] < 52 for r in rows)


def test_psnr_rgb_utuh_terpisah_dari_channel(data):
    rows = er.run_all_experiments(attacks=(), n_repeats=1)
    by_channel = {r["channel"]: r for r in rows}
    for ch in ("R", "G", "B"):      # MSE terbagi tiga channel -> PSNR_rgb lebih tinggi
        assert by_channel[ch]["PSNR_rgb"] > by_channel[ch]["PSNR_channel"] + 3.0


# ===========================================================================
# 5. Seluruh skenario
# ===========================================================================

def test_jumlah_baris_diharapkan():
    assert er.expected_row_count(n_repeats=1) == 54
    assert er.expected_row_count(n_repeats=10) == 270
    assert er.expected_row_count(channels=("Y",), n_repeats=10) == 45
    assert er.expected_row_count(hosts=("a", "b"), n_repeats=1) == 108


def test_seluruh_skenario_54_baris(rows_54):
    assert len(rows_54) == er.expected_row_count(n_repeats=1) == 54
    ids = [r["experiment_id"] for r in rows_54]
    assert len(set(ids)) == 54                                    # tanpa duplikat
    assert all(r["status"] == "success" for r in rows_54)
    assert all(set(r) == set(er.ROW_KEYS) for r in rows_54)
    assert sum(r["condition"] == "No Attack" for r in rows_54) == 6
    assert sum(r["condition"] == "With Attack" for r in rows_54) == 48
    for ch in ALL_CHANNELS:
        per_channel = [r for r in rows_54 if r["channel"] == ch]
        assert len(per_channel) == 9
        count = {}
        for r in per_channel:
            count[r["attack_type"]] = count.get(r["attack_type"], 0) + 1
        assert count == {None: 1, "Gaussian Noise": 2, "Salt and Pepper": 2,
                         "JPEG Compression": 2, "Median Filtering": 2}


def test_pengulangan_serangan_acak_270_baris_per_pasangan(data):
    host, wm = data
    rows = er.run_combination(HOST, WATERMARK, host, wm, "Y", n_repeats=10)
    assert len(rows) == 45
    assert len({r["experiment_id"] for r in rows}) == 45
    gauss = [r for r in rows if r["attack_type"] == "Gaussian Noise"]
    assert len(gauss) == 20 and sorted({r["repeat"] for r in gauss}) == list(range(10))
    assert all(r["repeat"] is None for r in rows if r["attack_type"] in
               ("JPEG Compression", "Median Filtering", None))


def test_embedding_hanya_enam_kali(monkeypatch):
    calls = []
    asli = er.embed_watermark_qim

    def spy(*args, **kwargs):
        calls.append(1)
        return asli(*args, **kwargs)

    monkeypatch.setattr(er, "embed_watermark_qim", spy)
    rows = er.run_all_experiments(attacks=_one_value_grid(), n_repeats=3)
    assert len(rows) == 6 * (1 + 3 + 3 + 1 + 1)       # serangan acak diulang 3 kali
    assert len(calls) == 6                    # tidak di-embed ulang untuk tiap serangan


def test_sumber_serangan_tidak_berubah(data):
    host, wm = data
    emb = er.embed_channel(HOST, WATERMARK, host, wm, "Cb", DELTA)
    sebelum = emb.base_u8.copy()
    for sc in er._scenarios(_one_value_grid(), 1, 42):
        if sc.spec is not None:
            er.run_attack_experiment(emb, sc, raise_on_error=True)
    assert np.array_equal(emb.base_u8, sebelum)
    for arr in (emb.base_u8, emb.original, emb.watermarked):
        assert not arr.flags.writeable
        with pytest.raises(ValueError):
            arr[0, 0] = 0


def test_psnr_attack_turun_seiring_kualitas_jpeg(rows_54):
    for ch in ALL_CHANNELS:
        jpeg = {r["attack_parameter"]: r["PSNR_attack"] for r in rows_54
                if r["channel"] == ch and r["attack_type"] == "JPEG Compression"}
        assert jpeg[50] > jpeg[20]
        ber = {r["attack_parameter"]: r["BER"] for r in rows_54
               if r["channel"] == ch and r["attack_type"] == "JPEG Compression"}
        assert ber[50] <= ber[20]


def test_baris_tidak_mengisi_metrik_yang_tidak_dihitung(rows_54):
    for r in rows_54:
        if r["condition"] == "No Attack":
            assert r["PSNR_attack"] is None and r["SSIM_attack"] is None
            assert all(r[k] is not None for k in ("PSNR_channel", "SSIM_channel", "NCC", "BER"))
        else:
            assert all(r[k] is None for k in
                       ("PSNR_channel", "SSIM_channel", "PSNR_rgb", "SSIM_rgb"))
            assert all(r[k] is not None for k in ("BER", "PSNR_attack", "SSIM_attack"))


# ===========================================================================
# 6. Seed dan reprodusibilitas
# ===========================================================================

def test_derive_seed_deterministik_dan_berbeda():
    s = er.derive_seed(42, "Gaussian Noise", 0.001, 0)
    assert s == er.derive_seed(42, "Gaussian Noise", 0.001, 0)
    assert isinstance(s, int) and s >= 0
    variasi = {
        er.derive_seed(43, "Gaussian Noise", 0.001, 0),
        er.derive_seed(42, "Salt and Pepper", 0.001, 0),
        er.derive_seed(42, "Gaussian Noise", 0.005, 0),
        er.derive_seed(42, "Gaussian Noise", 0.001, 1),
    }
    assert s not in variasi and len(variasi) == 4


def test_seed_berpasangan_antar_channel(rows_54):
    def seeds(channel):
        return {r["experiment_id"].split("_", 3)[3].split("_", 1)[1]: r["seed"]
                for r in rows_54 if r["channel"] == channel and r["seed"] is not None}
    referensi = seeds("R")
    assert len(referensi) == 4
    for ch in ALL_CHANNELS[1:]:
        assert seeds(ch) == referensi
    assert len(set(referensi.values())) == 4              # seed tiap kondisi berbeda
    assert all(r["seed"] is None for r in rows_54 if r["attack_type"] in
               ("JPEG Compression", "Median Filtering"))


def test_dua_run_seed_sama_hasil_identik():
    kecil = _one_value_grid()
    a = er.run_all_experiments(channels=("R", "Cb"), attacks=kecil, n_repeats=2, base_seed=7)
    b = er.run_all_experiments(channels=("R", "Cb"), attacks=kecil, n_repeats=2, base_seed=7)
    c = er.run_all_experiments(channels=("R", "Cb"), attacks=kecil, n_repeats=2, base_seed=8)

    def tanpa_waktu(rows):
        return [{k: v for k, v in r.items() if k != "duration_s"} for r in rows]

    def sama(x, y):
        return json.dumps(tanpa_waktu(x), sort_keys=True) == json.dumps(tanpa_waktu(y), sort_keys=True)

    assert sama(a, b)
    assert not sama(a, c)


# ===========================================================================
# 7. Kegagalan dan validasi argumen
# ===========================================================================

def _semua_metrik_none(row):
    return all(row[k] is None for k in er.METRIC_KEYS)


def test_kegagalan_ekstraksi_dicatat_semua_baris(monkeypatch):
    def rusak(*args, **kwargs):
        raise RuntimeError("ekstraksi sengaja gagal")

    monkeypatch.setattr(er, "extract_watermark_qim", rusak)
    rows = er.run_all_experiments(channels=("R",), attacks=_one_value_grid(), n_repeats=1)
    assert len(rows) == 5
    for r in rows:
        assert r["status"] == "failed" and r["error_stage"] == "extraction"
        assert "ekstraksi sengaja gagal" in r["error_message"]
        assert _semua_metrik_none(r)           # bukan 0


def test_kegagalan_satu_serangan_tidak_menghentikan_lainnya():
    def rusak(image, **kwargs):
        raise RuntimeError("serangan sengaja gagal")

    grid = list(_one_value_grid())
    grid[2] = er.AttackSpec("JPEG Compression", "jpeg", rusak, "quality", (90,), False)
    rows = er.run_all_experiments(channels=("R",), attacks=grid, n_repeats=1)
    status = {r["attack_type"]: (r["status"], r["error_stage"]) for r in rows}
    assert status["JPEG Compression"] == ("failed", "attack")
    assert all(v == ("success", None) for k, v in status.items() if k != "JPEG Compression")


def test_kegagalan_embedding_menandai_seluruh_channel(monkeypatch):
    asli = er.embed_watermark_qim
    panggilan = []

    def sekali_gagal(*args, **kwargs):
        panggilan.append(1)
        if len(panggilan) == 2:                     # channel kedua (G)
            raise ValueError("embedding sengaja gagal")
        return asli(*args, **kwargs)

    monkeypatch.setattr(er, "embed_watermark_qim", sekali_gagal)
    rows = er.run_all_experiments(channels=("R", "G", "B"), attacks=_one_value_grid(),
                                  n_repeats=1)
    assert len(rows) == 15                               # jumlah baris tetap lengkap
    for r in rows:
        if r["channel"] == "G":
            assert r["status"] == "failed" and r["error_stage"] == "embedding"
            assert _semua_metrik_none(r)
        else:
            assert r["status"] == "success"


def test_gagal_memuat_citra_dicatat():
    rows = er.run_all_experiments(hosts=("tidak_ada.png",), channels=("R", "G"),
                                  attacks=_one_value_grid(), n_repeats=1)
    assert len(rows) == er.expected_row_count(hosts=("tidak_ada.png",), channels=("R", "G"),
                                              attacks=_one_value_grid(), n_repeats=1) == 10
    assert all(r["status"] == "failed" and r["error_stage"] == "load" for r in rows)
    assert all(_semua_metrik_none(r) for r in rows)


def test_raise_on_error_melempar_ulang(monkeypatch):
    def rusak(*args, **kwargs):
        raise RuntimeError("sengaja")

    monkeypatch.setattr(er, "extract_watermark_qim", rusak)
    with pytest.raises(RuntimeError, match="sengaja"):
        er.run_all_experiments(channels=("R",), attacks=(), n_repeats=1, raise_on_error=True)


@pytest.mark.parametrize("kwargs, error", [
    ({"channels": ("X",)}, ValueError),
    ({"channels": ("R", "R")}, ValueError),
    ({"channels": ()}, ValueError),
    ({"hosts": ()}, ValueError),
    ({"n_repeats": 0}, ValueError),
    ({"n_repeats": 1.5}, TypeError),
    ({"n_repeats": True}, TypeError),
    ({"base_seed": -1}, ValueError),
    ({"delta": 0}, ValueError),
    ({"delta": -5.0}, ValueError),
    ({"delta": "30"}, ValueError),
])
def test_validasi_argumen(kwargs, error):
    with pytest.raises(error):
        er.run_all_experiments(attacks=(), **kwargs)


def test_kunci_serangan_duplikat_ditolak():
    spec = er.DEFAULT_ATTACK_GRID[0]
    with pytest.raises(ValueError):
        er.run_all_experiments(channels=("R",), attacks=(spec, spec))


# ===========================================================================
# 8. Checkpoint dan pemeriksaan oracle terpisah
# ===========================================================================

def test_checkpoint_jsonl(tmp_path):
    path = tmp_path / "bawah" / "run.jsonl"
    selesai = []
    rows = er.run_all_experiments(channels=("R", "Y"), attacks=_one_value_grid(), n_repeats=1,
                                  checkpoint_path=path,
                                  progress=lambda n, total, row: selesai.append((n, total)))
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(rows) == 10
    assert [json.loads(l)["experiment_id"] for l in lines] == [r["experiment_id"] for r in rows]
    assert selesai[0] == (1, 10) and selesai[-1] == (10, 10)
    # run kedua menimpa berkas (tidak menumpuk)
    er.run_all_experiments(channels=("R",), attacks=(), n_repeats=1, checkpoint_path=path)
    assert len(path.read_text(encoding="utf-8").splitlines()) == 1


def test_hitung_ulang_beberapa_baris_dengan_jalur_terpisah(data, rows_54):
    """Tiga baris dihitung ulang dari nol dengan fungsi paket lain; BER memakai Package 03."""
    host, wm = data
    by_id = {r["experiment_id"]: r for r in rows_54}
    kasus = [
        ("R", "4.2.03_logo_RGB_R_no_attack", None),
        ("Y", "4.2.03_logo_YCbCr_Y_gaussian_0.001", ("gaussian", 0.001)),
        ("Cb", "4.2.03_logo_YCbCr_Cb_jpeg_50", ("jpeg", 50)),
        ("G", "4.2.03_logo_RGB_G_median_3", ("median", 3)),
        ("B", "4.2.03_logo_RGB_B_saltpepper_0.01", ("saltpepper", 0.01)),
    ]
    for channel, exp_id, attack in kasus:
        row = by_id[exp_id]
        original, _, base = _independent_pipeline(host, wm, channel)
        if attack is None:
            terserang = base
        else:
            key, value = attack
            if key == "gaussian":
                terserang = gaussian_noise(base, variance=value, seed=row["seed"])
            elif key == "saltpepper":
                terserang = salt_and_pepper(base, amount=value, seed=row["seed"])
            elif key == "jpeg":
                terserang = jpeg_compression(base, quality=value)
            else:
                terserang = median_filtering(base, kernel_size=value)
        recovered = _extract_independent(terserang, wm.shape)
        ber03 = compute_extraction_statistics(recovered, wm)["ber"]
        assert row["BER"] == pytest.approx(ber03, abs=1e-15), exp_id
        if attack is not None:
            assert row["PSNR_attack"] == pytest.approx(_psnr_numpy(original, terserang), abs=1e-9)
            assert not np.array_equal(base, terserang)          # serangan benar-benar mengubah citra
