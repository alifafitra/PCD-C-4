"""
test_qim_extraction.py - Unit test untuk modules/qim_extraction.py (Package 03).

Test ini memverifikasi:
1. Konsistensi antara embedding (qim_embedding.py) dan extraction (qim_extraction.py).
2. Properti blind extraction.
3. Validasi input.
4. Akurasi bit pada kondisi ideal (tanpa noise/serangan).
"""

import numpy as np
import pytest

from modules.qim_embedding import embed_watermark_qim
from modules.qim_extraction import (
    DEFAULT_DELTA,
    extract_watermark_qim,
)


# ===========================================================================
# Fixture
# ===========================================================================

@pytest.fixture
def sample_coefficients() -> np.ndarray:
    """Koefisien DCT dummy: (32, 32) float64."""
    rng = np.random.default_rng(seed=42)
    return rng.uniform(-500.0, 500.0, size=(32, 32)).astype(np.float64)


@pytest.fixture
def sample_watermark() -> np.ndarray:
    """Watermark biner dummy: (32, 32) uint8."""
    rng = np.random.default_rng(seed=7)
    return rng.integers(0, 2, size=(32, 32), dtype=np.uint8)


@pytest.fixture
def all_zero_watermark() -> np.ndarray:
    return np.zeros((32, 32), dtype=np.uint8)


@pytest.fixture
def all_one_watermark() -> np.ndarray:
    return np.ones((32, 32), dtype=np.uint8)


# ===========================================================================
# A. Test Dasar Extraction
# ===========================================================================

class TestExtractWatermarkQimBasic:

    def test_returns_tuple_of_two(self, sample_coefficients, sample_watermark):
        """extract_watermark_qim harus mengembalikan tuple (ndarray, dict)."""
        modified, _ = embed_watermark_qim(sample_coefficients, sample_watermark)
        result = extract_watermark_qim(modified, watermark_shape=(32, 32))
        assert isinstance(result, tuple)
        assert len(result) == 2

    def test_recovered_shape_matches_watermark_shape(self, sample_coefficients, sample_watermark):
        """Shape watermark hasil extraction harus sesuai watermark_shape."""
        modified, _ = embed_watermark_qim(sample_coefficients, sample_watermark)
        recovered, _ = extract_watermark_qim(modified, watermark_shape=(32, 32))
        assert recovered.shape == (32, 32)

    def test_recovered_dtype_uint8(self, sample_coefficients, sample_watermark):
        """Watermark hasil extraction harus dtype uint8."""
        modified, _ = embed_watermark_qim(sample_coefficients, sample_watermark)
        recovered, _ = extract_watermark_qim(modified, watermark_shape=(32, 32))
        assert recovered.dtype == np.uint8

    def test_recovered_values_are_binary(self, sample_coefficients, sample_watermark):
        """Watermark hasil extraction harus hanya berisi nilai {0, 1}."""
        modified, _ = embed_watermark_qim(sample_coefficients, sample_watermark)
        recovered, _ = extract_watermark_qim(modified, watermark_shape=(32, 32))
        unique_vals = np.unique(recovered)
        assert set(unique_vals).issubset({0, 1})

    def test_extraction_info_keys(self, sample_coefficients, sample_watermark):
        """extraction_info harus berisi kunci yang diperlukan."""
        modified, _ = embed_watermark_qim(sample_coefficients, sample_watermark)
        _, info = extract_watermark_qim(modified, watermark_shape=(32, 32))
        required_keys = {"delta", "watermark_shape", "n_bits_extracted", "n_coefficients_used"}
        assert required_keys.issubset(set(info.keys()))

    def test_n_bits_extracted_matches_watermark_shape(self, sample_coefficients, sample_watermark):
        """n_bits_extracted harus sama dengan product watermark_shape."""
        modified, _ = embed_watermark_qim(sample_coefficients, sample_watermark)
        _, info = extract_watermark_qim(modified, watermark_shape=(32, 32))
        assert info["n_bits_extracted"] == 32 * 32


# ===========================================================================
# B. Test Konsistensi Embedding ↔ Extraction
# ===========================================================================

class TestEmbedExtractConsistency:

    @pytest.mark.parametrize("delta", [5.0, 15.0, 30.0, 50.0, 100.0])
    def test_perfect_recovery_various_delta(self, sample_coefficients, sample_watermark, delta):
        """
        Pada kondisi ideal (tanpa noise), extraction harus mendapatkan
        kembali watermark asli dengan sempurna (BER = 0).
        """
        modified, _ = embed_watermark_qim(
            sample_coefficients, sample_watermark, delta=delta
        )
        recovered, _ = extract_watermark_qim(
            modified, watermark_shape=(32, 32), delta=delta
        )
        np.testing.assert_array_equal(
            recovered, sample_watermark,
            err_msg=f"Extraction gagal untuk delta={delta}. BER harus 0 pada kondisi ideal.",
        )

    def test_perfect_recovery_all_zeros(self, sample_coefficients, all_zero_watermark):
        """Watermark semua-0 harus dapat diekstraksi sempurna."""
        delta = 30.0
        modified, _ = embed_watermark_qim(sample_coefficients, all_zero_watermark, delta=delta)
        recovered, _ = extract_watermark_qim(modified, watermark_shape=(32, 32), delta=delta)
        np.testing.assert_array_equal(recovered, all_zero_watermark)

    def test_perfect_recovery_all_ones(self, sample_coefficients, all_one_watermark):
        """Watermark semua-1 harus dapat diekstraksi sempurna."""
        delta = 30.0
        modified, _ = embed_watermark_qim(sample_coefficients, all_one_watermark, delta=delta)
        recovered, _ = extract_watermark_qim(modified, watermark_shape=(32, 32), delta=delta)
        np.testing.assert_array_equal(recovered, all_one_watermark)

    def test_wrong_delta_degrades_accuracy(self, sample_coefficients, sample_watermark):
        """
        Menggunakan delta yang berbeda antara embedding dan extraction
        harus menghasilkan BER > 0 (akurasi turun).
        """
        delta_embed = 30.0
        delta_extract_wrong = 50.0  # salah
        modified, _ = embed_watermark_qim(
            sample_coefficients, sample_watermark, delta=delta_embed
        )
        recovered, _ = extract_watermark_qim(
            modified, watermark_shape=(32, 32), delta=delta_extract_wrong
        )
        n_wrong = int(np.sum(recovered != sample_watermark))
        # Dengan delta yang salah, setidaknya sebagian bit akan salah
        assert n_wrong > 0, (
            "Menggunakan delta yang salah seharusnya mengakibatkan kesalahan bit."
        )

    def test_embedding_and_extraction_use_same_coefficient_order(
        self, sample_coefficients, sample_watermark
    ):
        """
        Verifikasi bahwa urutan koefisien saat embedding dan extraction konsisten.
        Ini diuji dengan memeriksa bit pertama dan terakhir.
        """
        delta = 30.0
        modified, _ = embed_watermark_qim(sample_coefficients, sample_watermark, delta=delta)
        recovered, _ = extract_watermark_qim(modified, watermark_shape=(32, 32), delta=delta)
        # Bit pertama harus sama
        assert recovered.ravel()[0] == sample_watermark.ravel()[0]
        # Bit terakhir harus sama
        assert recovered.ravel()[-1] == sample_watermark.ravel()[-1]

    def test_blind_extraction_does_not_need_original_coefficients(
        self, sample_coefficients, sample_watermark
    ):
        """
        Extraction tidak membutuhkan koefisien asli — hanya modified_coefficients dan delta.
        Ini diuji dengan memastikan fungsi dapat dipanggil tanpa koefisien asli.
        """
        delta = 30.0
        modified, _ = embed_watermark_qim(sample_coefficients, sample_watermark, delta=delta)
        # Memanggil extraction hanya dengan modified_coefficients, bukan koefisien asli
        recovered, _ = extract_watermark_qim(modified, watermark_shape=(32, 32), delta=delta)
        np.testing.assert_array_equal(recovered, sample_watermark)

    @pytest.mark.parametrize("wm_shape", [(16, 64), (64, 16), (8, 128)])
    def test_various_watermark_shapes_non_square(self, wm_shape):
        """
        Extraction bekerja pada berbagai ukuran watermark (tidak harus persegi).
        Kapasitas koefisien harus mencukupi.
        """
        wm_h, wm_w = wm_shape
        n_bits = wm_h * wm_w
        rng = np.random.default_rng(seed=99)
        # Buat koefisien dengan kapasitas yang cukup
        coeffs = rng.uniform(-200, 200, size=(wm_h, wm_w)).astype(np.float64)
        wm = rng.integers(0, 2, size=(wm_h, wm_w), dtype=np.uint8)
        delta = 30.0
        modified, _ = embed_watermark_qim(coeffs, wm, delta=delta)
        recovered, _ = extract_watermark_qim(modified, watermark_shape=wm_shape, delta=delta)
        np.testing.assert_array_equal(recovered, wm)


# ===========================================================================
# C. Test Validasi Input
# ===========================================================================

class TestExtractWatermarkQimValidation:

    def test_raises_on_non_ndarray_coefficients(self):
        """TypeError jika extracted_coefficients bukan ndarray."""
        with pytest.raises(TypeError, match="np.ndarray"):
            extract_watermark_qim([[1.0, 2.0], [3.0, 4.0]], watermark_shape=(2, 2))

    def test_raises_on_negative_delta(self, sample_coefficients):
        """ValueError jika delta <= 0."""
        with pytest.raises(ValueError, match="positif"):
            extract_watermark_qim(sample_coefficients, watermark_shape=(32, 32), delta=-5.0)

    def test_raises_on_zero_delta(self, sample_coefficients):
        """ValueError jika delta = 0."""
        with pytest.raises(ValueError):
            extract_watermark_qim(sample_coefficients, watermark_shape=(32, 32), delta=0.0)

    def test_raises_on_non_numeric_delta(self, sample_coefficients):
        """TypeError jika delta bukan numerik."""
        with pytest.raises(TypeError, match="numerik"):
            extract_watermark_qim(sample_coefficients, watermark_shape=(32, 32), delta="30")

    def test_raises_on_invalid_watermark_shape(self, sample_coefficients):
        """ValueError jika watermark_shape tidak valid (bukan 2 elemen)."""
        with pytest.raises(ValueError):
            extract_watermark_qim(sample_coefficients, watermark_shape=(32,))

    def test_raises_on_negative_watermark_shape(self, sample_coefficients):
        """ValueError jika watermark_shape mengandung nilai negatif atau nol."""
        with pytest.raises(ValueError):
            extract_watermark_qim(sample_coefficients, watermark_shape=(-32, 32))

    def test_raises_when_coefficients_smaller_than_watermark(self):
        """ValueError jika koefisien lebih sedikit dari bit yang dibutuhkan."""
        small_coeffs = np.ones((4, 4), dtype=np.float64)  # 16 elemen
        with pytest.raises(ValueError):
            extract_watermark_qim(small_coeffs, watermark_shape=(8, 8))  # butuh 64 bit

    def test_raises_on_coefficients_with_nan(self):
        """ValueError jika koefisien mengandung NaN."""
        bad_coeffs = np.ones((32, 32), dtype=np.float64)
        bad_coeffs[5, 5] = np.nan
        with pytest.raises(ValueError, match="NaN"):
            extract_watermark_qim(bad_coeffs, watermark_shape=(32, 32))

    def test_raises_on_1d_coefficients(self):
        """ValueError jika koefisien 1D."""
        with pytest.raises(ValueError, match="2D"):
            extract_watermark_qim(np.ones(1024), watermark_shape=(32, 32))

    def test_raises_on_empty_coefficients(self):
        """ValueError jika koefisien kosong."""
        with pytest.raises(ValueError, match="kosong"):
            extract_watermark_qim(np.zeros((0, 32), dtype=np.float64), watermark_shape=(0, 32))
