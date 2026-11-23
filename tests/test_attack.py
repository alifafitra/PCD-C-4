"""
test_attack_simulation.py - Tes mandiri modules/attack_simulation.py (Package 04, Tahap 1).

Menjalankan (dari folder root proyek):
    python -m pytest tests/test_attack_simulation.py -v

Kebanyakan tes memakai citra sintetis kecil (tanpa dataset). Satu kelompok tes di
bagian akhir memakai host di dataset/ untuk memeriksa kecocokan dengan Package 02-03
(otomatis dilewati bila dataset tidak ada).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from modules.attack_simulation import (
    gaussian_noise,
    jpeg_compression,
    median_filtering,
    salt_and_pepper,
)

# Satu pemanggilan per serangan dengan parameter sedang, untuk tes yang berlaku umum
SERANGAN = {
    "gaussian": lambda x: gaussian_noise(x, variance=0.005, seed=1),
    "salt_pepper": lambda x: salt_and_pepper(x, amount=0.05, seed=1),
    "jpeg": lambda x: jpeg_compression(x, quality=50),
    "median": lambda x: median_filtering(x, kernel_size=5),
}


@pytest.fixture
def textured():
    """Citra 64x64 uint8 bertekstur (gradien + noise ringan) agar serangan berefek."""
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:64, 0:64]
    base = 60 + 2 * xx + yy + rng.normal(0, 12, (64, 64))
    return np.clip(base, 0, 255).astype(np.uint8)


@pytest.fixture
def flat():
    """Citra 128x128 abu-abu rata (nilai 128): mudah memeriksa statistik noise."""
    return np.full((128, 128), 128, dtype=np.uint8)


def _psnr(a, b):
    mse = np.mean((a.astype(float) - b.astype(float)) ** 2)
    return np.inf if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


# ---------------------------------------------------------------------------
# 1. Dasar: berjalan, dtype, shape, rentang
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("nama", SERANGAN)
def test_berjalan_dtype_shape_rentang(nama, textured):
    hasil = SERANGAN[nama](textured)
    assert isinstance(hasil, np.ndarray)
    assert hasil.dtype == np.uint8
    assert hasil.shape == textured.shape
    assert hasil.min() >= 0 and hasil.max() <= 255


@pytest.mark.parametrize("nama", SERANGAN)
def test_menerima_float64_di_luar_rentang(nama, textured):
    """Channel float64 hasil rekonstruksi Package 02 tidak di-clip: harus tetap diterima."""
    channel = textured.astype(np.float64) + 0.4
    channel[0, 0] = -2.5
    channel[1, 1] = 258.0
    hasil = SERANGAN[nama](channel)
    assert hasil.dtype == np.uint8 and hasil.shape == textured.shape


@pytest.mark.parametrize("nama", SERANGAN)
def test_serangan_mengubah_citra(nama, textured):
    assert not np.array_equal(SERANGAN[nama](textured), textured)


@pytest.mark.parametrize("nama", SERANGAN)
def test_input_tidak_berubah(nama, textured):
    asli = textured.copy()
    SERANGAN[nama](textured)
    assert np.array_equal(textured, asli)

    asli_float = textured.astype(np.float64) + 0.3
    salinan = asli_float.copy()
    SERANGAN[nama](asli_float)
    assert np.array_equal(asli_float, salinan)


@pytest.mark.parametrize("nama", SERANGAN)
def test_hasil_bukan_view_dari_input(nama, textured):
    hasil = SERANGAN[nama](textured)
    assert not np.shares_memory(hasil, textured)


# ---------------------------------------------------------------------------
# 2. Gaussian noise
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("variance", [0.001, 0.005, 0.01, 0.02])
def test_gaussian_std_sesuai_skala_255(flat, variance):
    """variance (skala 0-1) harus menjadi sigma = sqrt(variance)*255 pada skala piksel."""
    hasil = gaussian_noise(flat, variance=variance, seed=0).astype(float)
    sigma_target = np.sqrt(variance) * 255
    assert hasil.std() == pytest.approx(sigma_target, rel=0.05)
    assert hasil.mean() == pytest.approx(128, abs=1.0)


def test_gaussian_mean_digeser_pada_skala_255(flat):
    hasil = gaussian_noise(flat, variance=0.001, mean=0.1, seed=0).astype(float)
    assert hasil.mean() == pytest.approx(128 + 25.5, abs=1.0)


def test_gaussian_makin_besar_variance_makin_besar_perubahan(textured):
    mae = [
        np.mean(np.abs(gaussian_noise(textured, variance=v, seed=3).astype(float) - textured))
        for v in (0.001, 0.005, 0.01, 0.02)
    ]
    assert mae == sorted(mae) and len(set(mae)) == 4


def test_gaussian_seed_reprodusibel(textured):
    a = gaussian_noise(textured, 0.01, seed=7)
    b = gaussian_noise(textured, 0.01, seed=7)
    c = gaussian_noise(textured, 0.01, seed=8)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


# ---------------------------------------------------------------------------
# 3. Salt and pepper
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("amount", [0.01, 0.03, 0.05, 0.10])
def test_salt_pepper_jumlah_piksel_tepat(flat, amount):
    hasil = salt_and_pepper(flat, amount=amount, salt_vs_pepper=0.5, seed=0)
    n_target = int(round(amount * flat.size))
    assert int(np.sum(hasil != 128)) == n_target
    assert int(np.sum(hasil == 255)) == int(round(n_target * 0.5))
    assert int(np.sum(hasil == 0)) == n_target - int(round(n_target * 0.5))


def test_salt_pepper_hanya_nilai_0_dan_255_pada_piksel_terkena(flat):
    hasil = salt_and_pepper(flat, amount=0.1, seed=0)
    assert set(np.unique(hasil)).issubset({0, 128, 255})


def test_salt_pepper_rasio_salt_vs_pepper(flat):
    hanya_salt = salt_and_pepper(flat, amount=0.05, salt_vs_pepper=1.0, seed=0)
    hanya_pepper = salt_and_pepper(flat, amount=0.05, salt_vs_pepper=0.0, seed=0)
    assert not np.any(hanya_salt == 0) and np.any(hanya_salt == 255)
    assert not np.any(hanya_pepper == 255) and np.any(hanya_pepper == 0)


def test_salt_pepper_seed_reprodusibel(textured):
    a = salt_and_pepper(textured, 0.05, seed=5)
    b = salt_and_pepper(textured, 0.05, seed=5)
    c = salt_and_pepper(textured, 0.05, seed=6)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


# ---------------------------------------------------------------------------
# 4. JPEG
# ---------------------------------------------------------------------------
def test_jpeg_makin_rendah_kualitas_makin_besar_distorsi(textured):
    psnr = [_psnr(textured, jpeg_compression(textured, q)) for q in (90, 70, 50, 30)]
    assert psnr == sorted(psnr, reverse=True) and len(set(psnr)) == 4


def test_jpeg_deterministik(textured):
    assert np.array_equal(jpeg_compression(textured, 70), jpeg_compression(textured, 70))


def test_jpeg_menerima_integer_numpy(textured):
    assert np.array_equal(
        jpeg_compression(textured, np.int64(70)), jpeg_compression(textured, 70)
    )


# ---------------------------------------------------------------------------
# 5. Median
# ---------------------------------------------------------------------------
def test_median_makin_besar_kernel_makin_besar_perubahan(textured):
    mae = [
        np.mean(np.abs(median_filtering(textured, k).astype(float) - textured))
        for k in (3, 5, 7)
    ]
    assert mae == sorted(mae) and len(set(mae)) == 3


def test_median_menghilangkan_salt_pepper():
    """Pada citra mulus, median 3x3 harus mengurangi gangguan impuls secara nyata.

    (Citra bertekstur noise tidak cocok untuk tes ini: median sendiri menghaluskan
    teksturnya sehingga bisa menyimpang dari citra asli lebih jauh daripada noise.)
    """
    yy, xx = np.mgrid[0:64, 0:64]
    mulus = np.clip(60 + 2 * xx + yy, 0, 255).astype(np.uint8)
    bernoise = salt_and_pepper(mulus, amount=0.05, seed=2)
    mae_noise = np.mean(np.abs(bernoise.astype(float) - mulus))
    mae_filter = np.mean(np.abs(median_filtering(bernoise, 3).astype(float) - mulus))
    assert mae_filter < 0.2 * mae_noise


def test_median_pada_citra_rata_tidak_berubah(flat):
    assert np.array_equal(median_filtering(flat, 5), flat)


def test_median_menerima_integer_numpy(textured):
    assert np.array_equal(median_filtering(textured, np.int32(3)), median_filtering(textured, 3))


# ---------------------------------------------------------------------------
# 6. Validasi input
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("nama", SERANGAN)
def test_input_tidak_valid(nama):
    f = SERANGAN[nama]
    with pytest.raises(TypeError):
        f([[1, 2], [3, 4]])                                    # bukan ndarray
    with pytest.raises(ValueError):
        f(np.zeros((8, 8, 3), dtype=np.uint8))                 # RGB 3D ditolak
    with pytest.raises(ValueError):
        f(np.zeros((0, 8), dtype=np.uint8))                    # kosong
    with pytest.raises(TypeError):
        f(np.zeros((16, 16), dtype=np.int32))                  # dtype tidak didukung
    with pytest.raises(TypeError):
        f(np.zeros((16, 16), dtype=bool))
    bad = np.full((16, 16), 100.0)
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        f(bad)                                                 # NaN
    bad[0, 0] = np.inf
    with pytest.raises(ValueError):
        f(bad)                                                 # Inf


# ---------------------------------------------------------------------------
# 7. Validasi parameter
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("variance", [0, -0.1, float("nan"), float("inf")])
def test_gaussian_variance_tidak_valid(textured, variance):
    with pytest.raises(ValueError):
        gaussian_noise(textured, variance=variance)


@pytest.mark.parametrize("variance", ["0.01", True, None])
def test_gaussian_variance_tipe_salah(textured, variance):
    with pytest.raises(TypeError):
        gaussian_noise(textured, variance=variance)


def test_gaussian_mean_tidak_valid(textured):
    with pytest.raises(ValueError):
        gaussian_noise(textured, mean=float("nan"))


@pytest.mark.parametrize("amount", [0, -0.1, 1.5, float("nan")])
def test_salt_pepper_amount_tidak_valid(textured, amount):
    with pytest.raises(ValueError):
        salt_and_pepper(textured, amount=amount)


def test_salt_pepper_amount_terlalu_kecil(textured):
    with pytest.raises(ValueError):
        salt_and_pepper(textured, amount=1e-9)


@pytest.mark.parametrize("svp", [-0.1, 1.1])
def test_salt_pepper_rasio_tidak_valid(textured, svp):
    with pytest.raises(ValueError):
        salt_and_pepper(textured, salt_vs_pepper=svp)


@pytest.mark.parametrize("quality", [0, 101, -5])
def test_jpeg_quality_di_luar_rentang(textured, quality):
    with pytest.raises(ValueError):
        jpeg_compression(textured, quality=quality)


@pytest.mark.parametrize("quality", [70.5, "70", True, None])
def test_jpeg_quality_tipe_salah(textured, quality):
    with pytest.raises(TypeError):
        jpeg_compression(textured, quality=quality)


@pytest.mark.parametrize("kernel", [0, 1, 2, 4, -3, 65])
def test_median_kernel_tidak_valid(textured, kernel):
    with pytest.raises(ValueError):
        median_filtering(textured, kernel_size=kernel)


@pytest.mark.parametrize("kernel", [3.0, "3", True, None])
def test_median_kernel_tipe_salah(textured, kernel):
    with pytest.raises(TypeError):
        median_filtering(textured, kernel_size=kernel)


def test_seed_tidak_valid(textured):
    with pytest.raises(ValueError):
        gaussian_noise(textured, seed=-1)
    with pytest.raises(TypeError):
        salt_and_pepper(textured, seed=1.5)


# ---------------------------------------------------------------------------
# 8. Kecocokan dengan Package 02-03 (memakai dataset; dilewati bila tidak ada)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def channel_watermarked():
    """Channel R watermarked (float64, belum dibulatkan) + parameter untuk extraction."""
    import config
    from modules.color_conversion import get_six_channels
    from modules.hybrid_dwt_dct import (
        prepare_embedding_coefficients,
        reconstruct_from_embedding_coefficients,
    )
    from modules.image_loader import (
        list_host_images,
        list_watermark_images,
        load_host_image,
        load_watermark_image,
    )
    from modules.preprocessing import preprocess_host, preprocess_watermark
    from modules.qim_embedding import embed_watermark_qim

    if not list_host_images() or not list_watermark_images():
        pytest.skip("dataset host/watermark tidak tersedia")
    host = preprocess_host(load_host_image(list_host_images()[0].name))
    wm = preprocess_watermark(load_watermark_image(list_watermark_images()[0].name))
    channel = get_six_channels(host)["R"]
    coefficients, context = prepare_embedding_coefficients(channel)
    modified, _ = embed_watermark_qim(coefficients, wm, config.QIM_DELTA)
    watermarked = reconstruct_from_embedding_coefficients(context, modified)
    return watermarked, wm, config.QIM_DELTA


@pytest.mark.parametrize("nama", SERANGAN)
def test_hasil_serangan_bisa_diekstraksi_package03(nama, channel_watermarked):
    from modules.hybrid_dwt_dct import extract_dct_coefficients
    from modules.qim_extraction import extract_watermark_qim

    watermarked, wm, delta = channel_watermarked
    attacked = SERANGAN[nama](watermarked)                  # input float64 apa adanya
    assert attacked.shape == watermarked.shape and attacked.dtype == np.uint8
    recovered, _ = extract_watermark_qim(extract_dct_coefficients(attacked), wm.shape, delta)
    assert recovered.shape == wm.shape
    assert set(np.unique(recovered)).issubset({0, 1})


def test_jpeg_ringan_masih_bisa_diekstraksi(channel_watermarked):
    """JPEG 90 pada Δ baseline seharusnya hampir tidak merusak watermark (bukti kecocokan)."""
    from modules.hybrid_dwt_dct import extract_dct_coefficients
    from modules.qim_extraction import extract_watermark_qim

    watermarked, wm, delta = channel_watermarked
    attacked = jpeg_compression(watermarked, 90)
    recovered, _ = extract_watermark_qim(extract_dct_coefficients(attacked), wm.shape, delta)
    assert float(np.mean(recovered != wm)) <= 0.05