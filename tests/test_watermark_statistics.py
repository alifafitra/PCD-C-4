"""
test_watermark_statistics.py - Unit test untuk modules/watermark_statistics.py (Package 03).

Test ini memverifikasi:
1. Ketepatan perhitungan statistik perubahan koefisien.
2. Ketepatan perhitungan BER.
3. Penanganan input tidak valid.
4. Konsistensi antara compute_embedding_statistics, compute_extraction_statistics,
   dan compute_full_watermark_statistics.
"""

import numpy as np
import pytest

from modules.qim_embedding import embed_watermark_qim
from modules.qim_extraction import extract_watermark_qim
from modules.watermark_statistics import (
    compute_embedding_statistics,
    compute_extraction_statistics,
    compute_full_watermark_statistics,
)


# ===========================================================================
# Fixture
# ===========================================================================

@pytest.fixture
def sample_coefficients() -> np.ndarray:
    rng = np.random.default_rng(seed=10)
    return rng.uniform(-400.0, 400.0, size=(32, 32)).astype(np.float64)


@pytest.fixture
def sample_watermark() -> np.ndarray:
    rng = np.random.default_rng(seed=11)
    return rng.integers(0, 2, size=(32, 32), dtype=np.uint8)


@pytest.fixture
def embed_result(sample_coefficients, sample_watermark):
    """Hasil embedding: (modified_coefficients, embedding_info)."""
    return embed_watermark_qim(sample_coefficients, sample_watermark, delta=30.0)


@pytest.fixture
def extract_result(embed_result, sample_watermark):
    """Hasil extraction dari koefisien ter-embed."""
    modified, _ = embed_result
    recovered, info = extract_watermark_qim(modified, watermark_shape=(32, 32), delta=30.0)
    return recovered, info


# ===========================================================================
# A. Test compute_embedding_statistics
# ===========================================================================

class TestComputeEmbeddingStatistics:

    def test_returns_dict(self, embed_result):
        """compute_embedding_statistics harus mengembalikan dict."""
        modified, info = embed_result
        original = info["original_coefficients"]
        stats = compute_embedding_statistics(original, modified)
        assert isinstance(stats, dict)

    def test_required_keys_present(self, embed_result):
        """Semua kunci statistik yang diperlukan harus ada."""
        modified, info = embed_result
        original = info["original_coefficients"]
        stats = compute_embedding_statistics(original, modified)
        required_keys = {
            "n_bits_watermark",
            "n_coefficients_used",
            "n_coefficients_changed",
            "mean_abs_change",
            "min_abs_change",
            "max_abs_change",
            "total_abs_change",
            "percent_coefficients_changed",
            "delta",
            "watermark_shape",
        }
        assert required_keys.issubset(set(stats.keys()))

    def test_n_coefficients_used_correct(self, embed_result):
        """n_coefficients_used harus sama dengan ukuran koefisien."""
        modified, info = embed_result
        original = info["original_coefficients"]
        stats = compute_embedding_statistics(original, modified)
        assert stats["n_coefficients_used"] == 32 * 32

    def test_n_coefficients_changed_is_nonnegative(self, embed_result):
        """n_coefficients_changed harus >= 0."""
        modified, info = embed_result
        original = info["original_coefficients"]
        stats = compute_embedding_statistics(original, modified)
        assert stats["n_coefficients_changed"] >= 0

    def test_n_coefficients_changed_leq_total(self, embed_result):
        """n_coefficients_changed tidak boleh melebihi total koefisien."""
        modified, info = embed_result
        original = info["original_coefficients"]
        stats = compute_embedding_statistics(original, modified)
        assert stats["n_coefficients_changed"] <= stats["n_coefficients_used"]

    def test_mean_abs_change_nonnegative(self, embed_result):
        """mean_abs_change harus >= 0."""
        modified, info = embed_result
        original = info["original_coefficients"]
        stats = compute_embedding_statistics(original, modified)
        assert stats["mean_abs_change"] >= 0.0

    def test_max_abs_change_geq_min_abs_change(self, embed_result):
        """max_abs_change >= min_abs_change."""
        modified, info = embed_result
        original = info["original_coefficients"]
        stats = compute_embedding_statistics(original, modified)
        if stats["n_coefficients_changed"] > 0:
            assert stats["max_abs_change"] >= stats["min_abs_change"]

    def test_percent_changed_in_valid_range(self, embed_result):
        """percent_coefficients_changed harus dalam [0, 100]."""
        modified, info = embed_result
        original = info["original_coefficients"]
        stats = compute_embedding_statistics(original, modified)
        assert 0.0 <= stats["percent_coefficients_changed"] <= 100.0

    def test_total_abs_change_equals_sum(self, embed_result):
        """total_abs_change harus sama dengan jumlah |perubahan|."""
        modified, info = embed_result
        original = info["original_coefficients"]
        stats = compute_embedding_statistics(original, modified)
        expected_total = float(np.sum(np.abs(modified - original)))
        assert stats["total_abs_change"] == pytest.approx(expected_total, rel=1e-10)

    def test_no_change_scenario(self):
        """Jika koefisien identik, semua perubahan harus 0."""
        coeffs = np.ones((32, 32), dtype=np.float64) * 100.0
        stats = compute_embedding_statistics(coeffs, coeffs.copy())
        assert stats["n_coefficients_changed"] == 0
        assert stats["mean_abs_change"] == pytest.approx(0.0)
        assert stats["total_abs_change"] == pytest.approx(0.0)
        assert stats["percent_coefficients_changed"] == pytest.approx(0.0)
        assert stats["min_abs_change"] == pytest.approx(0.0)
        assert stats["max_abs_change"] == pytest.approx(0.0)

    def test_delta_stored_when_provided(self, embed_result):
        """delta harus tersimpan jika diberikan."""
        modified, info = embed_result
        original = info["original_coefficients"]
        stats = compute_embedding_statistics(original, modified, delta=30.0)
        assert stats["delta"] == pytest.approx(30.0)

    def test_delta_none_when_not_provided(self, embed_result):
        """delta harus None jika tidak diberikan."""
        modified, info = embed_result
        original = info["original_coefficients"]
        stats = compute_embedding_statistics(original, modified)
        assert stats["delta"] is None

    def test_watermark_shape_stored(self, embed_result, sample_watermark):
        """watermark_shape harus menyimpan shape koefisien."""
        modified, info = embed_result
        original = info["original_coefficients"]
        stats = compute_embedding_statistics(original, modified, watermark_binary=sample_watermark)
        assert stats["watermark_shape"] == (32, 32)

    def test_n_bits_uses_watermark_size_when_provided(self, embed_result, sample_watermark):
        """n_bits_watermark harus sesuai ukuran watermark_binary jika diberikan."""
        modified, info = embed_result
        original = info["original_coefficients"]
        stats = compute_embedding_statistics(original, modified, watermark_binary=sample_watermark)
        assert stats["n_bits_watermark"] == sample_watermark.size

    def test_raises_on_shape_mismatch(self):
        """ValueError jika shape original dan modified berbeda."""
        orig = np.ones((32, 32), dtype=np.float64)
        mod = np.ones((16, 64), dtype=np.float64)
        with pytest.raises(ValueError, match="[Ss]hape"):
            compute_embedding_statistics(orig, mod)

    def test_raises_on_non_ndarray(self):
        """TypeError jika input bukan ndarray."""
        with pytest.raises(TypeError, match="np.ndarray"):
            compute_embedding_statistics([[1.0, 2.0]], [[1.5, 2.5]])


# ===========================================================================
# B. Test compute_extraction_statistics
# ===========================================================================

class TestComputeExtractionStatistics:

    def test_returns_dict(self, extract_result):
        """compute_extraction_statistics harus mengembalikan dict."""
        recovered, _ = extract_result
        stats = compute_extraction_statistics(recovered)
        assert isinstance(stats, dict)

    def test_basic_keys_without_original(self, extract_result):
        """Kunci dasar harus ada meski watermark_original tidak diberikan."""
        recovered, _ = extract_result
        stats = compute_extraction_statistics(recovered)
        basic_keys = {"n_bits_extracted", "watermark_shape", "n_bits_zero", "n_bits_one"}
        assert basic_keys.issubset(set(stats.keys()))

    def test_ber_keys_with_original(self, extract_result, sample_watermark):
        """Kunci BER harus ada jika watermark_original diberikan."""
        recovered, _ = extract_result
        stats = compute_extraction_statistics(recovered, watermark_original=sample_watermark)
        ber_keys = {"n_bits_correct", "n_bits_wrong", "ber", "accuracy_percent"}
        assert ber_keys.issubset(set(stats.keys()))

    def test_ber_zero_on_perfect_extraction(self, embed_result, sample_watermark):
        """BER harus 0 jika extraction sempurna (kondisi ideal)."""
        modified, _ = embed_result
        recovered, _ = extract_watermark_qim(modified, watermark_shape=(32, 32), delta=30.0)
        stats = compute_extraction_statistics(recovered, watermark_original=sample_watermark)
        assert stats["ber"] == pytest.approx(0.0, abs=1e-10)
        assert stats["accuracy_percent"] == pytest.approx(100.0, abs=1e-10)

    def test_ber_one_on_all_flipped(self, sample_watermark):
        """BER harus 1 jika semua bit terbalik."""
        flipped = 1 - sample_watermark  # balik semua bit
        stats = compute_extraction_statistics(flipped, watermark_original=sample_watermark)
        assert stats["ber"] == pytest.approx(1.0, abs=1e-10)
        assert stats["accuracy_percent"] == pytest.approx(0.0, abs=1e-10)

    def test_ber_calculation_correctness(self, sample_watermark):
        """Verifikasi perhitungan BER secara manual."""
        # Buat watermark dengan 25% bit salah
        recovered = sample_watermark.copy()
        n_total = recovered.size
        n_flip = n_total // 4  # 25% bit dibalik
        idx = np.arange(n_total)
        rng = np.random.default_rng(seed=5)
        rng.shuffle(idx)
        flat = recovered.ravel()
        flat[idx[:n_flip]] = 1 - flat[idx[:n_flip]]  # balik 25% bit
        recovered = flat.reshape(sample_watermark.shape)

        stats = compute_extraction_statistics(recovered, watermark_original=sample_watermark)
        expected_ber = n_flip / n_total
        assert stats["ber"] == pytest.approx(expected_ber, abs=1e-10)

    def test_n_bits_extracted_correct(self, extract_result):
        """n_bits_extracted harus sesuai ukuran watermark yang diekstraksi."""
        recovered, _ = extract_result
        stats = compute_extraction_statistics(recovered)
        assert stats["n_bits_extracted"] == recovered.size

    def test_n_bits_zero_plus_one_equals_total(self, extract_result):
        """n_bits_zero + n_bits_one harus = n_bits_extracted."""
        recovered, _ = extract_result
        stats = compute_extraction_statistics(recovered)
        assert stats["n_bits_zero"] + stats["n_bits_one"] == stats["n_bits_extracted"]

    def test_ber_in_valid_range(self, extract_result, sample_watermark):
        """BER harus dalam [0, 1]."""
        recovered, _ = extract_result
        stats = compute_extraction_statistics(recovered, watermark_original=sample_watermark)
        assert 0.0 <= stats["ber"] <= 1.0

    def test_n_bits_correct_plus_wrong_equals_total(self, extract_result, sample_watermark):
        """n_bits_correct + n_bits_wrong harus = total bit."""
        recovered, _ = extract_result
        stats = compute_extraction_statistics(recovered, watermark_original=sample_watermark)
        assert stats["n_bits_correct"] + stats["n_bits_wrong"] == sample_watermark.size

    def test_raises_on_non_binary_recovered(self):
        """ValueError jika watermark_recovered mengandung nilai selain 0/1."""
        bad = np.full((32, 32), 2, dtype=np.uint8)
        with pytest.raises(ValueError, match="0 atau 1"):
            compute_extraction_statistics(bad)

    def test_raises_on_non_ndarray(self):
        """TypeError jika input bukan ndarray."""
        with pytest.raises(TypeError, match="np.ndarray"):
            compute_extraction_statistics([[0, 1], [1, 0]])

    def test_ber_not_in_output_when_no_original(self, extract_result):
        """Jika watermark_original tidak diberikan, 'ber' tidak ada di output."""
        recovered, _ = extract_result
        stats = compute_extraction_statistics(recovered)
        assert "ber" not in stats


# ===========================================================================
# C. Test compute_full_watermark_statistics
# ===========================================================================

class TestComputeFullWatermarkStatistics:

    def test_returns_dict_with_three_sections(self, embed_result, extract_result, sample_watermark):
        """Output harus berisi kunci 'embedding', 'extraction', dan 'summary'."""
        modified, info = embed_result
        original = info["original_coefficients"]
        recovered, _ = extract_result
        full = compute_full_watermark_statistics(
            original, modified, sample_watermark, recovered, delta=30.0
        )
        assert "embedding" in full
        assert "extraction" in full
        assert "summary" in full

    def test_summary_contains_ber(self, embed_result, extract_result, sample_watermark):
        """summary harus mengandung BER."""
        modified, info = embed_result
        original = info["original_coefficients"]
        recovered, _ = extract_result
        full = compute_full_watermark_statistics(
            original, modified, sample_watermark, recovered, delta=30.0
        )
        assert "ber" in full["summary"]

    def test_summary_ber_matches_extraction_ber(
        self, embed_result, extract_result, sample_watermark
    ):
        """BER di summary harus sama dengan BER di extraction."""
        modified, info = embed_result
        original = info["original_coefficients"]
        recovered, _ = extract_result
        full = compute_full_watermark_statistics(
            original, modified, sample_watermark, recovered, delta=30.0
        )
        assert full["summary"]["ber"] == pytest.approx(
            full["extraction"]["ber"], abs=1e-10
        )

    def test_summary_delta_matches_input(self, embed_result, extract_result, sample_watermark):
        """delta di summary harus sesuai dengan nilai yang diberikan."""
        modified, info = embed_result
        original = info["original_coefficients"]
        recovered, _ = extract_result
        full = compute_full_watermark_statistics(
            original, modified, sample_watermark, recovered, delta=30.0
        )
        assert full["summary"]["delta"] == pytest.approx(30.0)

    def test_full_stats_ber_zero_on_ideal_conditions(
        self, embed_result, sample_watermark
    ):
        """BER harus 0 pada kondisi ideal (embedding dan extraction sempurna)."""
        modified, info = embed_result
        original = info["original_coefficients"]
        recovered, _ = extract_watermark_qim(modified, watermark_shape=(32, 32), delta=30.0)
        full = compute_full_watermark_statistics(
            original, modified, sample_watermark, recovered, delta=30.0
        )
        assert full["summary"]["ber"] == pytest.approx(0.0, abs=1e-10)

    def test_embedding_section_is_dict(self, embed_result, extract_result, sample_watermark):
        """'embedding' section harus dict."""
        modified, info = embed_result
        original = info["original_coefficients"]
        recovered, _ = extract_result
        full = compute_full_watermark_statistics(
            original, modified, sample_watermark, recovered
        )
        assert isinstance(full["embedding"], dict)

    def test_extraction_section_is_dict(self, embed_result, extract_result, sample_watermark):
        """'extraction' section harus dict."""
        modified, info = embed_result
        original = info["original_coefficients"]
        recovered, _ = extract_result
        full = compute_full_watermark_statistics(
            original, modified, sample_watermark, recovered
        )
        assert isinstance(full["extraction"], dict)


# ===========================================================================
# D. Test Integrasi End-to-End Statistik
# ===========================================================================

class TestStatisticsEndToEnd:

    def test_full_pipeline_statistics_consistency(self):
        """
        Test integrasi: embed → extract → statistics.
        Semua nilai statistik harus konsisten satu sama lain.
        """
        rng = np.random.default_rng(seed=99)
        coefficients = rng.uniform(-300, 300, size=(32, 32)).astype(np.float64)
        watermark = rng.integers(0, 2, size=(32, 32), dtype=np.uint8)
        delta = 25.0

        # Embedding
        modified, emb_info = embed_watermark_qim(coefficients, watermark, delta=delta)
        original = emb_info["original_coefficients"]

        # Extraction
        recovered, _ = extract_watermark_qim(modified, watermark_shape=(32, 32), delta=delta)

        # Statistik lengkap
        full = compute_full_watermark_statistics(
            original, modified, watermark, recovered, delta=delta
        )

        # Verifikasi konsistensi
        assert full["summary"]["n_bits_watermark"] == watermark.size
        assert full["embedding"]["n_coefficients_used"] == coefficients.size
        assert full["extraction"]["n_bits_extracted"] == watermark.size
        assert full["summary"]["ber"] == pytest.approx(0.0, abs=1e-10)
        assert full["summary"]["accuracy_percent"] == pytest.approx(100.0, abs=1e-10)
        assert 0.0 <= full["summary"]["percent_coefficients_changed"] <= 100.0
        assert full["summary"]["mean_abs_change"] >= 0.0
