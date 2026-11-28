"""
test_evaluation.py - Tes untuk modules/evaluation.py (Package 04, Tahap 2).

Menjalankan (dari folder root proyek):
    python -m pytest tests/test_evaluation.py
    pytest tests/test_evaluation.py          # juga bisa: root proyek ditambahkan ke sys.path di bawah

Kelompok tes:
    1. PSNR      2. SSIM      3. NCC      4. BER
    5. Pembungkus (evaluate_imperceptibility / evaluate_robustness)
    6. Konsistensi BER dengan Package 03
    7. Integrasi embed -> extract tanpa serangan pada enam channel (data repo)
"""
import sys
from pathlib import Path

import numpy as np
import pytest

# Agar `pytest tests/test_evaluation.py` (tanpa `python -m`) juga menemukan modul proyek.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from modules.evaluation import (  # noqa: E402
    calculate_ber,
    calculate_ncc,
    calculate_psnr,
    calculate_ssim,
    evaluate_imperceptibility,
    evaluate_robustness,
)


# ---------------------------------------------------------------------------
# Data uji sederhana
# ---------------------------------------------------------------------------

def _image(seed=0, shape=(64, 64)):
    """Citra uint8 acak yang dapat diulang."""
    return np.random.default_rng(seed).integers(0, 256, size=shape, dtype=np.uint8)


def _watermark(seed=0, shape=(32, 32)):
    """Watermark biner uint8 {0,1} tidak seimbang (+-55% bit 1) seperti logo penelitian."""
    return (np.random.default_rng(seed).random(shape) < 0.55).astype(np.uint8)


def _flip(wm, n_wrong, seed=1):
    """Salinan watermark dengan tepat n_wrong bit dibalik."""
    out = wm.copy().ravel()
    idx = np.random.default_rng(seed).choice(out.size, n_wrong, replace=False)
    out[idx] ^= 1
    return out.reshape(wm.shape)


# ===========================================================================
# 1. PSNR
# ===========================================================================

class TestPSNR:
    def test_identik_inf(self):
        img = _image()
        assert calculate_psnr(img, img.copy()) == float("inf")

    def test_selisih_konstan_1_uint8(self):
        # MSE = 1  ->  PSNR = 20 log10(255) = 48,1308 dB
        img = np.full((16, 16), 100, dtype=np.uint8)
        assert calculate_psnr(img, img + 1) == pytest.approx(20 * np.log10(255), abs=1e-9)
        assert calculate_psnr(img, img + 1) == pytest.approx(48.13, abs=0.005)

    def test_tidak_overflow_uint8(self):
        # 0 vs 255: uint8 tanpa cast akan overflow; MSE harus 255^2 -> PSNR = 0 dB
        a = np.zeros((8, 8), dtype=np.uint8)
        b = np.full((8, 8), 255, dtype=np.uint8)
        assert calculate_psnr(a, b) == pytest.approx(0.0, abs=1e-9)

    def test_citra_sangat_berbeda_psnr_rendah(self):
        assert calculate_psnr(_image(0), _image(1)) < 15.0

    def test_float64_di_luar_rentang(self):
        # channel watermarked Package 02 tidak di-clip; data_range tetap 255
        a = np.full((8, 8), 255.0)
        b = a + 1.5
        assert calculate_psnr(a, b) == pytest.approx(10 * np.log10(255 ** 2 / 1.5 ** 2))

    def test_rgb_3d(self):
        a = _image(0, (16, 16, 3))
        assert calculate_psnr(a, a.copy()) == float("inf")
        assert np.isfinite(calculate_psnr(a, _image(1, (16, 16, 3))))

    def test_ukuran_berbeda(self):
        with pytest.raises(ValueError):
            calculate_psnr(_image(shape=(8, 8)), _image(shape=(8, 9)))

    @pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
    def test_nan_inf_ditolak(self, bad):
        a = np.ones((8, 8))
        b = a.copy()
        b[0, 0] = bad
        with pytest.raises(ValueError):
            calculate_psnr(a, b)
        with pytest.raises(ValueError):
            calculate_psnr(b, a)

    def test_tipe_tidak_valid(self):
        with pytest.raises(TypeError):
            calculate_psnr([[1, 2]], np.ones((1, 2)))
        with pytest.raises(TypeError):
            calculate_psnr(np.array([["a", "b"]]), np.array([["a", "b"]]))
        with pytest.raises(TypeError):
            calculate_psnr(np.ones((2, 2), dtype=bool), np.ones((2, 2), dtype=bool))

    def test_kosong_dan_skalar(self):
        with pytest.raises(ValueError):
            calculate_psnr(np.array([]), np.array([]))
        with pytest.raises(ValueError):
            calculate_psnr(np.array(1.0), np.array(1.0))

    @pytest.mark.parametrize("bad", [0, -1, np.nan, np.inf])
    def test_data_range_tidak_valid(self, bad):
        a = _image()
        with pytest.raises(ValueError):
            calculate_psnr(a, a, data_range=bad)

    def test_data_range_bukan_bilangan(self):
        a = _image()
        with pytest.raises(TypeError):
            calculate_psnr(a, a, data_range="255")
        with pytest.raises(TypeError):
            calculate_psnr(a, a, data_range=True)

    def test_input_tidak_berubah(self):
        a, b = _image(0), _image(1)
        a0, b0 = a.copy(), b.copy()
        calculate_psnr(a, b)
        assert np.array_equal(a, a0) and np.array_equal(b, b0)
        assert a.dtype == np.uint8 and b.dtype == np.uint8


# ===========================================================================
# 2. SSIM
# ===========================================================================

class TestSSIM:
    def test_identik_satu(self):
        img = _image()
        assert calculate_ssim(img, img.copy()) == pytest.approx(1.0, abs=1e-12)

    def test_noise_menurunkan_ssim(self):
        rng = np.random.default_rng(3)
        img = np.tile(np.linspace(0, 255, 64), (64, 1))
        noisy = img + rng.normal(0, 20, img.shape)
        value = calculate_ssim(img, noisy)
        assert 0.0 < value < 1.0

    def test_noise_lebih_besar_ssim_lebih_rendah(self):
        rng = np.random.default_rng(4)
        img = np.tile(np.linspace(0, 255, 64), (64, 1))
        low = calculate_ssim(img, img + rng.normal(0, 5, img.shape))
        high = calculate_ssim(img, img + rng.normal(0, 40, img.shape))
        assert high < low

    def test_float_di_luar_rentang(self):
        c = np.random.default_rng(5).uniform(-1.5, 256.4, (32, 32))
        assert calculate_ssim(c, c.copy()) == pytest.approx(1.0, abs=1e-12)

    def test_rgb_3d(self):
        img = _image(0, (16, 16, 3))
        assert calculate_ssim(img, img.copy()) == pytest.approx(1.0, abs=1e-12)
        assert calculate_ssim(img, _image(1, (16, 16, 3))) < 1.0

    def test_ukuran_berbeda(self):
        with pytest.raises(ValueError):
            calculate_ssim(_image(shape=(16, 16)), _image(shape=(16, 17)))

    def test_citra_terlalu_kecil(self):
        a = np.ones((6, 6))
        with pytest.raises(ValueError, match="terlalu kecil"):
            calculate_ssim(a, a)
        with pytest.raises(ValueError, match="terlalu kecil"):
            calculate_ssim(np.ones((100, 5)), np.ones((100, 5)))

    def test_tepat_ukuran_window(self):
        a = _image(shape=(7, 7))
        assert calculate_ssim(a, a.copy()) == pytest.approx(1.0, abs=1e-12)

    def test_ndim_tidak_didukung(self):
        a = np.ones(64)
        with pytest.raises(ValueError):
            calculate_ssim(a, a)
        b = np.ones((8, 8, 8, 3))
        with pytest.raises(ValueError):
            calculate_ssim(b, b)

    def test_nan_ditolak(self):
        a = np.ones((16, 16))
        b = a.copy()
        b[0, 0] = np.nan
        with pytest.raises(ValueError):
            calculate_ssim(a, b)

    def test_data_range_dipakai_eksplisit(self):
        # data_range lebih kecil -> konstanta stabilitas lebih kecil -> SSIM berbeda
        rng = np.random.default_rng(6)
        a = rng.uniform(0, 255, (32, 32))
        b = a + rng.normal(0, 10, a.shape)
        assert calculate_ssim(a, b, data_range=255.0) != calculate_ssim(a, b, data_range=100.0)

    def test_input_tidak_berubah(self):
        a, b = _image(0), _image(1)
        a0, b0 = a.copy(), b.copy()
        calculate_ssim(a, b)
        assert np.array_equal(a, a0) and np.array_equal(b, b0)
        assert a.dtype == np.uint8 and b.dtype == np.uint8


# ===========================================================================
# 3. NCC
# ===========================================================================

class TestNCC:
    def test_identik_satu(self):
        wm = _watermark()
        assert calculate_ncc(wm, wm.copy()) == pytest.approx(1.0, abs=1e-12)

    def test_terbalik_total_min_satu(self):
        wm = _watermark()
        assert calculate_ncc(wm, 1 - wm) == pytest.approx(-1.0, abs=1e-12)

    def test_pola_berbeda_sesuai_np_corrcoef(self):
        a, b = _watermark(0), _watermark(1)
        expected = np.corrcoef(a.ravel().astype(float), b.ravel().astype(float))[0, 1]
        assert calculate_ncc(a, b) == pytest.approx(expected, abs=1e-12)

    def test_acak_mendekati_nol_sedangkan_nc_mentah_menggembung(self):
        wm = _watermark(0)
        rnd = _watermark(7)                          # tanpa hubungan dengan wm
        assert abs(calculate_ncc(wm, rnd)) < 0.15
        nc_mentah = np.sum(wm * rnd) / np.sqrt(np.sum(wm ** 2) * np.sum(rnd ** 2))
        assert nc_mentah > 0.4                       # alasan memakai zero-mean

    def test_rentang_dan_tidak_melebihi_satu(self):
        wm = _watermark()
        value = calculate_ncc(wm, wm)
        assert -1.0 <= value <= 1.0

    def test_konstan_identik_satu(self):
        zeros = np.zeros((8, 8), dtype=np.uint8)
        ones = np.ones((8, 8), dtype=np.uint8)
        assert calculate_ncc(zeros, zeros.copy()) == 1.0
        assert calculate_ncc(ones, ones.copy()) == 1.0

    def test_konstan_berbeda_nan(self):
        zeros = np.zeros((8, 8), dtype=np.uint8)
        ones = np.ones((8, 8), dtype=np.uint8)
        assert np.isnan(calculate_ncc(zeros, ones))

    def test_satu_konstan_nan(self):
        zeros = np.zeros((32, 32), dtype=np.uint8)
        assert np.isnan(calculate_ncc(zeros, _watermark()))
        assert np.isnan(calculate_ncc(_watermark(), zeros))

    def test_ukuran_berbeda(self):
        with pytest.raises(ValueError):
            calculate_ncc(np.zeros((8, 8)), np.zeros((8, 9)))

    def test_nan_ditolak(self):
        a = _watermark().astype(float)
        b = a.copy()
        b[0, 0] = np.nan
        with pytest.raises(ValueError):
            calculate_ncc(a, b)

    def test_kira_kira_satu_kurang_dua_ber_untuk_kesalahan_acak(self):
        # Sanity longgar (bukan identitas ketat): untuk pembalikan bit acak,
        # NCC ~ 1 - 2*BER walau proporsi bit 1 tidak seimbang.
        wm = _watermark(0)
        for n_wrong in (0, 100, 256, 512):
            ext = _flip(wm, n_wrong)
            assert calculate_ncc(wm, ext) == pytest.approx(1 - 2 * calculate_ber(wm, ext), abs=0.06)

    def test_input_tidak_berubah(self):
        a, b = _watermark(0), _watermark(1)
        a0, b0 = a.copy(), b.copy()
        calculate_ncc(a, b)
        assert np.array_equal(a, a0) and np.array_equal(b, b0)
        assert a.dtype == np.uint8 and b.dtype == np.uint8


# ===========================================================================
# 4. BER
# ===========================================================================

class TestBER:
    def test_semua_benar_nol(self):
        wm = _watermark()
        assert calculate_ber(wm, wm.copy()) == 0.0

    def test_sepuluh_salah_dari_1024(self):
        wm = _watermark()
        assert calculate_ber(wm, _flip(wm, 10)) == pytest.approx(10 / 1024, abs=1e-15)

    def test_semua_terbalik_satu(self):
        wm = _watermark()
        assert calculate_ber(wm, 1 - wm) == 1.0

    def test_dtype_berbeda_isi_sama(self):
        wm = _watermark()
        ext = _flip(wm, 37)
        expected = calculate_ber(wm, ext)
        for dtype in (np.uint8, np.int64, np.float64, np.float32, np.bool_):
            assert calculate_ber(wm.astype(dtype), ext.astype(dtype)) == expected
        assert calculate_ber(wm.astype(np.bool_), ext.astype(np.uint8)) == expected

    def test_ukuran_berbeda_tidak_dipotong(self):
        wm = _watermark()
        with pytest.raises(ValueError):
            calculate_ber(wm, wm[:16, :])
        with pytest.raises(ValueError):
            calculate_ber(wm, wm.ravel())

    @pytest.mark.parametrize("bad", [2, -1, 255])
    def test_nilai_selain_nol_satu_integer(self, bad):
        wm = _watermark()
        ext = wm.copy()
        ext[0, 0] = bad if bad >= 0 else 0
        if bad < 0:
            ext = ext.astype(np.int16)
            ext[0, 0] = bad
        with pytest.raises(ValueError):
            calculate_ber(wm, ext)
        with pytest.raises(ValueError):
            calculate_ber(ext, wm)

    def test_float_non_biner_dan_nan_ditolak(self):
        wm = _watermark().astype(float)
        for bad in (0.5, np.nan, np.inf):
            ext = wm.copy()
            ext[0, 0] = bad
            with pytest.raises(ValueError):
                calculate_ber(wm, ext)

    def test_tipe_tidak_valid(self):
        wm = _watermark()
        with pytest.raises(TypeError):
            calculate_ber(wm.tolist(), wm)
        with pytest.raises(TypeError):
            calculate_ber(wm, np.array([["0"] * 32] * 32))

    def test_kosong_dan_skalar(self):
        with pytest.raises(ValueError):
            calculate_ber(np.array([], dtype=np.uint8), np.array([], dtype=np.uint8))
        with pytest.raises(ValueError):
            calculate_ber(np.array(1), np.array(1))

    def test_input_tidak_berubah(self):
        wm = _watermark()
        ext = _flip(wm, 5).astype(np.float64)
        wm0, ext0 = wm.copy(), ext.copy()
        calculate_ber(wm, ext)
        assert np.array_equal(wm, wm0) and np.array_equal(ext, ext0)
        assert wm.dtype == np.uint8 and ext.dtype == np.float64


# ===========================================================================
# 5. Pembungkus
# ===========================================================================

class TestWrappers:
    def test_imperceptibility_tanpa_rgb(self):
        a = _image(0)
        b = np.clip(a.astype(float) + 1, 0, 255)
        result = evaluate_imperceptibility(a, b)
        assert set(result) == {"PSNR_channel", "SSIM_channel", "PSNR_rgb", "SSIM_rgb"}
        assert result["PSNR_channel"] == calculate_psnr(a, b)
        assert result["SSIM_channel"] == calculate_ssim(a, b)
        assert result["PSNR_rgb"] is None and result["SSIM_rgb"] is None

    def test_imperceptibility_dengan_rgb(self):
        rgb = _image(0, (32, 32, 3))
        rgb_w = np.clip(rgb.astype(int) + 1, 0, 255).astype(np.uint8)
        result = evaluate_imperceptibility(rgb[:, :, 0], rgb_w[:, :, 0], rgb, rgb_w)
        assert result["PSNR_rgb"] == calculate_psnr(rgb, rgb_w)
        assert result["SSIM_rgb"] == calculate_ssim(rgb, rgb_w)

    def test_imperceptibility_rgb_setengah_diberikan(self):
        a = _image(0)
        rgb = _image(0, (16, 16, 3))
        with pytest.raises(ValueError):
            evaluate_imperceptibility(a, a, original_rgb=rgb)
        with pytest.raises(ValueError):
            evaluate_imperceptibility(a, a, watermarked_rgb=rgb)

    def test_robustness_tanpa_serangan(self):
        wm = _watermark()
        ext = _flip(wm, 10)
        result = evaluate_robustness(wm, ext)
        assert set(result) == {"NCC", "BER"}
        assert result["BER"] == pytest.approx(10 / 1024)
        assert result["NCC"] == calculate_ncc(wm, ext)

    def test_robustness_dengan_serangan(self):
        wm = _watermark()
        ref = _image(0)
        att = _image(1)
        result = evaluate_robustness(wm, wm.copy(), ref, att)
        assert set(result) == {"NCC", "BER", "PSNR_attack", "SSIM_attack"}
        assert result["PSNR_attack"] == calculate_psnr(ref, att)
        assert result["SSIM_attack"] == calculate_ssim(ref, att)

    def test_robustness_channel_setengah_diberikan(self):
        wm = _watermark()
        with pytest.raises(ValueError):
            evaluate_robustness(wm, wm, reference_channel=_image())
        with pytest.raises(ValueError):
            evaluate_robustness(wm, wm, attacked_channel=_image())

    def test_pembungkus_meneruskan_error_validasi(self):
        wm = _watermark()
        with pytest.raises(ValueError):
            evaluate_robustness(wm, wm[:16, :])


# ===========================================================================
# 6. Konsistensi BER dengan Package 03
# ===========================================================================

class TestKonsistensiPackage03:
    def test_ber_sama_pada_input_valid(self):
        from modules.watermark_statistics import compute_extraction_statistics
        wm = _watermark()
        for n_wrong in (0, 1, 10, 333, 1024):
            ext = wm.copy() if n_wrong == 0 else _flip(wm, n_wrong)
            ber03 = compute_extraction_statistics(ext, wm)["ber"]
            assert calculate_ber(wm, ext) == pytest.approx(ber03, abs=1e-15)

    def test_perbedaan_perilaku_ukuran_berbeda_terdokumentasi(self):
        # Package 03 dan Package 04 sama-sama menolak shape yang tidak cocok.
        from modules.watermark_statistics import compute_extraction_statistics
        wm = _watermark()
        with pytest.raises(ValueError):
            compute_extraction_statistics(wm[:16, :], wm)
        with pytest.raises(ValueError):
            calculate_ber(wm, wm[:16, :])


# ===========================================================================
# 7. Integrasi: embed -> extract tanpa serangan, enam channel (dataset repo)
# ===========================================================================

@pytest.fixture(scope="module")
def pipeline():
    """Host, watermark, dan hasil embedding Δ = 30 untuk keenam channel."""
    import config
    from modules.color_conversion import get_six_channels
    from modules.hybrid_dwt_dct import (
        prepare_embedding_coefficients,
        reconstruct_from_embedding_coefficients,
    )
    from modules.image_loader import load_host_image, load_watermark_image
    from modules.preprocessing import preprocess_host, preprocess_watermark
    from modules.qim_embedding import embed_watermark_qim

    host = preprocess_host(load_host_image("4.2.03.png"))
    wm = preprocess_watermark(load_watermark_image("logo.png"))
    delta = float(config.QIM_DELTA)
    out = {}
    for name, channel in get_six_channels(host).items():
        coefficients, context = prepare_embedding_coefficients(channel)
        modified, _ = embed_watermark_qim(coefficients, wm, delta)
        watermarked = reconstruct_from_embedding_coefficients(context, modified)
        out[name] = (channel, watermarked)
    return {"host": host, "wm": wm, "delta": delta, "channels": out}


@pytest.mark.parametrize("name", ["R", "G", "B", "Y", "Cb", "Cr"])
def test_integrasi_tanpa_serangan(pipeline, name):
    from modules.hybrid_dwt_dct import extract_dct_coefficients
    from modules.qim_extraction import extract_watermark_qim

    wm, delta = pipeline["wm"], pipeline["delta"]
    original, watermarked = pipeline["channels"][name]
    base_u8 = np.clip(np.rint(watermarked), 0, 255).astype(np.uint8)
    recovered, _ = extract_watermark_qim(extract_dct_coefficients(base_u8), wm.shape, delta)

    robust = evaluate_robustness(wm, recovered)
    assert robust["BER"] == 0.0
    assert robust["NCC"] == pytest.approx(1.0, abs=1e-12)

    imperceptibility = evaluate_imperceptibility(original, watermarked)
    # Rentang kasar yang masuk akal untuk Δ = 60 (terukur +-47 dB pada data repo)
    assert 44.0 < imperceptibility["PSNR_channel"] < 52.0
    assert 0.99 < imperceptibility["SSIM_channel"] <= 1.0


def test_integrasi_psnr_rgb_utuh(pipeline):
    """Perakitan RGB utuh (tugas runner) lalu evaluasi; PSNR_rgb dibedakan dari PSNR_channel."""
    from modules.color_conversion import (
        merge_rgb, merge_ycbcr, rgb_to_ycbcr, split_rgb, split_ycbcr, ycbcr_to_rgb_uint8,
    )
    host = pipeline["host"]

    r, g, b = split_rgb(host)
    r_w = np.clip(np.rint(pipeline["channels"]["R"][1]), 0, 255).astype(np.uint8)
    rgb_w_from_r = merge_rgb(r_w, g, b)

    y, cb, cr = split_ycbcr(rgb_to_ycbcr(host))
    rgb_w_from_y = ycbcr_to_rgb_uint8(merge_ycbcr(pipeline["channels"]["Y"][1], cb, cr))

    res_r = evaluate_imperceptibility(
        pipeline["channels"]["R"][0], pipeline["channels"]["R"][1], host, rgb_w_from_r)
    res_y = evaluate_imperceptibility(
        pipeline["channels"]["Y"][0], pipeline["channels"]["Y"][1], host, rgb_w_from_y)

    # Embedding di satu channel RGB: MSE RGB utuh = MSE channel / 3  -> PSNR_rgb lebih tinggi
    assert res_r["PSNR_rgb"] > res_r["PSNR_channel"] + 3.0
    for res in (res_r, res_y):
        assert np.isfinite(res["PSNR_rgb"]) and 0.99 < res["SSIM_rgb"] <= 1.0