"""
test_qim_embedding.py - Unit test untuk modules/qim_embedding.py (Package 03).

Test ini bersifat terisolasi — menggunakan array koefisien dummy untuk menguji
logika QIM secara murni, TANPA memanggil pipeline DWT-DCT yang sebenarnya.

Namun, pada test integrasi (test_integration_*) digunakan array yang bentuknya
sesuai kontrak hybrid_dwt_dct.py: shape (32, 32) float64.
"""

import numpy as np
import pytest

from modules.qim_embedding import (
    DEFAULT_DELTA,
    embed_watermark_qim,
    to_binary_watermark,
)


# ===========================================================================
# Fixture
# ===========================================================================

@pytest.fixture
def sample_coefficients() -> np.ndarray:
    """Koefisien DCT dummy: (32, 32) float64, nilainya bervariasi."""
    rng = np.random.default_rng(seed=0)
    return rng.uniform(-500.0, 500.0, size=(32, 32)).astype(np.float64)


@pytest.fixture
def sample_watermark() -> np.ndarray:
    """Watermark biner dummy: (32, 32) uint8, pola checkerboard."""
    wm = np.zeros((32, 32), dtype=np.uint8)
    wm[::2, ::2] = 1
    wm[1::2, 1::2] = 1
    return wm


@pytest.fixture
def all_zero_watermark() -> np.ndarray:
    """Watermark semua-nol."""
    return np.zeros((32, 32), dtype=np.uint8)


@pytest.fixture
def all_one_watermark() -> np.ndarray:
    """Watermark semua-satu."""
    return np.ones((32, 32), dtype=np.uint8)


# ===========================================================================
# A. Test Dasar Embedding
# ===========================================================================

class TestEmbedWatermarkQimBasic:

    def test_returns_tuple_of_two(self, sample_coefficients, sample_watermark):
        """embed_watermark_qim harus mengembalikan tuple (ndarray, dict)."""
        result = embed_watermark_qim(sample_coefficients, sample_watermark)
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_modified_coefficients_shape(self, sample_coefficients, sample_watermark):
        """Output modified_coefficients harus berukuran sama dengan input."""
        modified, _ = embed_watermark_qim(sample_coefficients, sample_watermark)
        assert modified.shape == sample_coefficients.shape

    def test_modified_coefficients_dtype_float64(self, sample_coefficients, sample_watermark):
        """Output modified_coefficients harus float64."""
        modified, _ = embed_watermark_qim(sample_coefficients, sample_watermark)
        assert modified.dtype == np.float64

    def test_embedding_info_keys(self, sample_coefficients, sample_watermark):
        """embedding_info harus berisi semua kunci yang diperlukan."""
        _, info = embed_watermark_qim(sample_coefficients, sample_watermark)
        required_keys = {
            "delta",
            "watermark_shape",
            "n_bits_embedded",
            "n_coefficients_used",
            "original_coefficients",
        }
        assert required_keys.issubset(set(info.keys()))

    def test_n_bits_embedded_matches_watermark(self, sample_coefficients, sample_watermark):
        """n_bits_embedded harus sama dengan jumlah piksel watermark."""
        _, info = embed_watermark_qim(sample_coefficients, sample_watermark)
        assert info["n_bits_embedded"] == sample_watermark.size

    def test_n_coefficients_used_matches_capacity(self, sample_coefficients, sample_watermark):
        """n_coefficients_used harus sama dengan ukuran koefisien."""
        _, info = embed_watermark_qim(sample_coefficients, sample_watermark)
        assert info["n_coefficients_used"] == sample_coefficients.size

    def test_original_coefficients_not_modified(self, sample_coefficients, sample_watermark):
        """embed_watermark_qim tidak boleh mengubah selected_coefficients in-place."""
        coeffs_copy = sample_coefficients.copy()
        embed_watermark_qim(sample_coefficients, sample_watermark)
        np.testing.assert_array_equal(sample_coefficients, coeffs_copy)

    def test_delta_stored_in_info(self, sample_coefficients, sample_watermark):
        """delta yang digunakan harus tersimpan di embedding_info."""
        custom_delta = 42.5
        _, info = embed_watermark_qim(sample_coefficients, sample_watermark, delta=custom_delta)
        assert info["delta"] == pytest.approx(custom_delta)


# ===========================================================================
# B. Test Validitas QIM — Properti Matematis
# ===========================================================================

class TestQimMathematicalProperties:

    def test_all_zero_watermark_embedding(self, sample_coefficients, all_zero_watermark):
        """Bit 0 → koefisien harus jatuh ke kelipatan delta."""
        delta = 30.0
        modified, _ = embed_watermark_qim(sample_coefficients, all_zero_watermark, delta=delta)
        # Untuk bit 0: modified = delta * round(x / delta)
        # Maka modified / delta harus mendekati bilangan bulat
        ratio = modified.ravel() / delta
        np.testing.assert_allclose(ratio, np.round(ratio), atol=1e-10)

    def test_all_one_watermark_embedding(self, sample_coefficients, all_one_watermark):
        """Bit 1 → koefisien harus jatuh ke (k + 0.5) * delta."""
        delta = 30.0
        modified, _ = embed_watermark_qim(sample_coefficients, all_one_watermark, delta=delta)
        # Untuk bit 1: modified = k*delta + delta/2 = (k+0.5)*delta
        # Maka (modified - delta/2) / delta harus mendekati bilangan bulat
        ratio = (modified.ravel() - delta / 2.0) / delta
        np.testing.assert_allclose(ratio, np.round(ratio), atol=1e-10)

    def test_modified_different_from_original(self, sample_coefficients, sample_watermark):
        """Koefisien setelah embedding harus berbeda dari asli (kecuali koefisien sudah tepat)."""
        delta = 30.0
        modified, info = embed_watermark_qim(sample_coefficients, sample_watermark, delta=delta)
        original = info["original_coefficients"]
        # Setidaknya sebagian besar koefisien harus berubah
        # (kemungkinan sangat kecil semua sudah tepat di grid)
        n_changed = np.sum(np.abs(modified - original) > 1e-10)
        assert n_changed > 0, "Embedding seharusnya mengubah setidaknya satu koefisien."

    def test_delta_affects_magnitude_of_change(self, sample_coefficients, sample_watermark):
        """Delta lebih besar → perubahan koefisien lebih besar secara rata-rata."""
        _, info_small = embed_watermark_qim(sample_coefficients, sample_watermark, delta=5.0)
        _, info_large = embed_watermark_qim(sample_coefficients, sample_watermark, delta=100.0)
        orig = info_small["original_coefficients"]
        mod_small = embed_watermark_qim(sample_coefficients, sample_watermark, delta=5.0)[0]
        mod_large = embed_watermark_qim(sample_coefficients, sample_watermark, delta=100.0)[0]
        mean_change_small = np.mean(np.abs(mod_small - orig))
        mean_change_large = np.mean(np.abs(mod_large - orig))
        # Delta besar → rentang kuantisasi lebih besar → perubahan lebih besar
        assert mean_change_large >= mean_change_small * 0.9  # toleransi 10%

    def test_no_finite_violation(self, sample_coefficients, sample_watermark):
        """Koefisien hasil embedding harus semua finite (tidak NaN atau Inf)."""
        modified, _ = embed_watermark_qim(sample_coefficients, sample_watermark)
        assert np.all(np.isfinite(modified))


# ===========================================================================
# C. Test Validasi Input
# ===========================================================================

class TestEmbedWatermarkQimValidation:

    def test_raises_on_non_ndarray_coefficients(self, sample_watermark):
        """TypeError jika selected_coefficients bukan ndarray."""
        with pytest.raises(TypeError, match="np.ndarray"):
            embed_watermark_qim([[1.0, 2.0], [3.0, 4.0]], sample_watermark)

    def test_raises_on_non_ndarray_watermark(self, sample_coefficients):
        """TypeError jika watermark_binary bukan ndarray."""
        with pytest.raises(TypeError, match="np.ndarray"):
            embed_watermark_qim(sample_coefficients, [[0, 1], [1, 0]])

    def test_raises_on_watermark_non_binary(self, sample_coefficients):
        """ValueError jika watermark_binary mengandung nilai selain 0/1."""
        bad_wm = np.full((32, 32), 2, dtype=np.uint8)
        with pytest.raises(ValueError, match="0 atau 1"):
            embed_watermark_qim(sample_coefficients, bad_wm)

    def test_raises_on_watermark_float_values(self, sample_coefficients):
        """ValueError jika watermark_binary mengandung nilai float selain 0/1."""
        bad_wm = np.full((32, 32), 0.5)
        with pytest.raises(ValueError):
            embed_watermark_qim(sample_coefficients, bad_wm)

    def test_raises_on_negative_delta(self, sample_coefficients, sample_watermark):
        """ValueError jika delta <= 0."""
        with pytest.raises(ValueError, match="positif"):
            embed_watermark_qim(sample_coefficients, sample_watermark, delta=-10.0)

    def test_raises_on_zero_delta(self, sample_coefficients, sample_watermark):
        """ValueError jika delta = 0."""
        with pytest.raises(ValueError):
            embed_watermark_qim(sample_coefficients, sample_watermark, delta=0.0)

    def test_raises_on_non_numeric_delta(self, sample_coefficients, sample_watermark):
        """TypeError jika delta bukan numerik."""
        with pytest.raises(TypeError, match="numerik"):
            embed_watermark_qim(sample_coefficients, sample_watermark, delta="30")

    def test_raises_on_shape_mismatch(self, sample_coefficients):
        """ValueError jika dimensi koefisien dan watermark tidak cocok."""
        wrong_wm = np.zeros((16, 64), dtype=np.uint8)  # ukuran total sama, tapi shape beda
        with pytest.raises(ValueError, match="[Dd]imensi"):
            embed_watermark_qim(sample_coefficients, wrong_wm)

    def test_raises_when_capacity_insufficient(self):
        """ValueError jika koefisien lebih sedikit dari bit watermark."""
        # Koefisien kecil (4,4) = 16 elemen, watermark (8,8) = 64 bit
        small_coeffs = np.ones((4, 4), dtype=np.float64)
        large_wm = np.ones((8, 8), dtype=np.uint8)
        with pytest.raises(ValueError, match="[Kk]apasitas"):
            embed_watermark_qim(small_coeffs, large_wm)

    def test_raises_on_1d_coefficients(self, sample_watermark):
        """ValueError jika koefisien 1D."""
        flat_coeffs = np.ones(1024, dtype=np.float64)
        with pytest.raises(ValueError, match="2D"):
            embed_watermark_qim(flat_coeffs, sample_watermark)

    def test_raises_on_3d_watermark(self, sample_coefficients):
        """ValueError jika watermark 3D."""
        rgb_wm = np.zeros((32, 32, 3), dtype=np.uint8)
        with pytest.raises(ValueError, match="2D"):
            embed_watermark_qim(sample_coefficients, rgb_wm)

    def test_raises_on_coefficients_with_nan(self, sample_watermark):
        """ValueError jika koefisien mengandung NaN."""
        bad_coeffs = np.ones((32, 32), dtype=np.float64)
        bad_coeffs[0, 0] = np.nan
        with pytest.raises(ValueError, match="NaN"):
            embed_watermark_qim(bad_coeffs, sample_watermark)

    def test_raises_on_coefficients_with_inf(self, sample_watermark):
        """ValueError jika koefisien mengandung Inf."""
        bad_coeffs = np.ones((32, 32), dtype=np.float64)
        bad_coeffs[0, 0] = np.inf
        with pytest.raises(ValueError, match="Inf"):
            embed_watermark_qim(bad_coeffs, sample_watermark)


# ===========================================================================
# D. Test to_binary_watermark
# ===========================================================================

class TestToBinaryWatermark:

    def test_converts_grayscale_to_binary(self):
        """to_binary_watermark harus menghasilkan array {0, 1}."""
        gray = np.array([[0, 100, 200], [50, 150, 250]], dtype=np.uint8)
        binary = to_binary_watermark(gray)
        assert set(np.unique(binary)).issubset({0, 1})

    def test_white_is_one_default(self):
        """Default: piksel terang → 1."""
        gray = np.array([[0, 255], [0, 255]], dtype=np.uint8)
        binary = to_binary_watermark(gray)
        # 255 > threshold (127.5) → 1
        assert binary[0, 1] == 1
        assert binary[0, 0] == 0

    def test_white_is_zero(self):
        """white_is_one=False: piksel terang → 0."""
        gray = np.array([[0, 255], [0, 255]], dtype=np.uint8)
        binary = to_binary_watermark(gray, white_is_one=False)
        assert binary[0, 1] == 0
        assert binary[0, 0] == 1

    def test_custom_threshold(self):
        """Threshold custom harus dipakai."""
        gray = np.array([[0, 100, 200], [50, 150, 250]], dtype=np.uint8)
        binary = to_binary_watermark(gray, threshold=180.0)
        # Hanya 200 dan 250 yang > 180
        assert binary[0, 2] == 1
        assert binary[1, 2] == 1
        assert binary[0, 0] == 0

    def test_raises_on_non_2d(self):
        """ValueError jika input bukan 2D."""
        with pytest.raises(ValueError, match="2D"):
            to_binary_watermark(np.ones((5, 5, 3), dtype=np.uint8))

    def test_output_dtype_uint8(self):
        """Output harus uint8."""
        gray = np.arange(25, dtype=np.uint8).reshape(5, 5)
        binary = to_binary_watermark(gray)
        assert binary.dtype == np.uint8
