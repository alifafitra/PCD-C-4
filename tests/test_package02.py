"""
test_package02.py - Unit test Package 02 (DWT Haar, DCT, Hybrid DWT-DCT, Statistik).

Menguji:
    A. DWT Haar (dwt_haar.py)
    B. DCT Transform (dct_transform.py)
    C. Selected Coefficients
    D. Coefficient Replacement
    E. Hybrid DWT-DCT Pipeline (hybrid_dwt_dct.py)
    F. Enam Kanal (R, G, B, Y, Cb, Cr)
    G. Blind Extraction
    H. Statistics (transform_statistics.py)

Menjalankan:
    cd d:\\SEMESTER5\\PCD\\PCD-C-4
    C:\\Users\\ACER\\AppData\\Local\\Programs\\Python\\Python310\\python.exe -m pytest tests/test_package02.py -v

Catatan:
    * Semua test menggunakan data dummy (array random) — tidak memerlukan dataset nyata.
    * Data dummy bukan representasi watermarking nyata.
    * Test koefisien dummy BUKAN simulasi QIM.
"""

from __future__ import annotations

import sys
import os
import numpy as np
import pytest

# Pastikan root project ada di sys.path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# ---------------------------------------------------------------------------
# Import modul Package 02
# ---------------------------------------------------------------------------
from modules.dwt_haar import (
    validate_dwt_input,
    apply_haar_dwt,
    inverse_haar_dwt,
    calculate_subband_energy,
)
from modules.dct_transform import (
    divide_into_blocks,
    apply_dct,
    inverse_dct,
    apply_dct_blocks,
    inverse_dct_blocks,
    get_selected_coefficients,
    replace_selected_coefficients,
)
from modules.hybrid_dwt_dct import (
    prepare_embedding_coefficients,
    reconstruct_from_embedding_coefficients,
    extract_dct_coefficients,
    run_transform_roundtrip,
    run_coefficient_replacement_test,
    _get_embedding_block_indices,
)
from modules.transform_statistics import (
    calculate_array_statistics,
    calculate_dwt_statistics,
    calculate_dct_statistics,
    calculate_hybrid_statistics,
    export_statistics_csv,
    export_dwt_statistics_csv,
)


# ===========================================================================
# Fixture
# ===========================================================================

@pytest.fixture
def channel_1024():
    """Kanal dummy 1024×1024 float64 (simulasi kanal host nyata)."""
    rng = np.random.default_rng(seed=0)
    return rng.uniform(0, 255, (1024, 1024)).astype(np.float64)


@pytest.fixture
def channel_512():
    """Kanal dummy 512×512 float64."""
    rng = np.random.default_rng(seed=1)
    return rng.uniform(0, 255, (512, 512)).astype(np.float64)


@pytest.fixture
def channel_1024_uint8():
    """Kanal dummy 1024×1024 uint8 (simulasi kanal R, G, atau B)."""
    rng = np.random.default_rng(seed=2)
    return rng.integers(0, 256, (1024, 1024), dtype=np.uint8)


@pytest.fixture
def ll_512(channel_1024):
    """LL sub-band 512×512 dari DWT kanal 1024×1024."""
    ll, lh, hl, hh = apply_haar_dwt(channel_1024)
    return ll


@pytest.fixture
def dct_blocks_512(ll_512):
    """DCT blocks dari LL 512×512."""
    return apply_dct_blocks(ll_512)


# ===========================================================================
# A. Test DWT Haar
# ===========================================================================

class TestDWTHaar:

    def test_validate_dwt_input_valid(self, channel_1024):
        """validate_dwt_input tidak raise untuk input valid."""
        validate_dwt_input(channel_1024)  # tidak boleh raise

    def test_validate_dwt_input_not_ndarray(self):
        """TypeError untuk bukan ndarray."""
        with pytest.raises(TypeError):
            validate_dwt_input([[1, 2], [3, 4]])

    def test_validate_dwt_input_not_2d(self):
        """ValueError untuk input 3D."""
        with pytest.raises(ValueError):
            validate_dwt_input(np.ones((64, 64, 3)))

    def test_validate_dwt_input_empty(self):
        """ValueError untuk array kosong."""
        with pytest.raises(ValueError):
            validate_dwt_input(np.array([]).reshape(0, 0))

    def test_validate_dwt_input_nan(self):
        """ValueError untuk input mengandung NaN."""
        arr = np.ones((64, 64), dtype=np.float64)
        arr[0, 0] = np.nan
        with pytest.raises(ValueError):
            validate_dwt_input(arr)

    def test_validate_dwt_input_inf(self):
        """ValueError untuk input mengandung Inf."""
        arr = np.ones((64, 64), dtype=np.float64)
        arr[10, 10] = np.inf
        with pytest.raises(ValueError):
            validate_dwt_input(arr)

    def test_subband_shapes_1024(self, channel_1024):
        """LL, LH, HL, HH harus berukuran 512×512 untuk input 1024×1024."""
        ll, lh, hl, hh = apply_haar_dwt(channel_1024)
        assert ll.shape == (512, 512), f"LL shape salah: {ll.shape}"
        assert lh.shape == (512, 512), f"LH shape salah: {lh.shape}"
        assert hl.shape == (512, 512), f"HL shape salah: {hl.shape}"
        assert hh.shape == (512, 512), f"HH shape salah: {hh.shape}"

    def test_subband_dtype_float64(self, channel_1024_uint8):
        """Sub-band harus float64 meskipun input uint8."""
        ll, lh, hl, hh = apply_haar_dwt(channel_1024_uint8)
        for name, sb in zip(("LL", "LH", "HL", "HH"), (ll, lh, hl, hh)):
            assert sb.dtype == np.float64, f"{name} dtype bukan float64: {sb.dtype}"

    def test_dwt_inverse_roundtrip_float64(self, channel_1024):
        """Inverse DWT menghasilkan rekonstruksi dengan MSE < 1e-20."""
        ll, lh, hl, hh = apply_haar_dwt(channel_1024)
        recon = inverse_haar_dwt((ll, lh, hl, hh), original_shape=channel_1024.shape)
        mse = float(np.mean((channel_1024 - recon) ** 2))
        assert mse < 1e-20, f"DWT roundtrip MSE terlalu besar: {mse:.2e}"

    def test_dwt_inverse_roundtrip_uint8(self, channel_1024_uint8):
        """Inverse DWT dari input uint8 menghasilkan rekonstruksi yang akurat."""
        channel_f64 = channel_1024_uint8.astype(np.float64)
        ll, lh, hl, hh = apply_haar_dwt(channel_1024_uint8)
        recon = inverse_haar_dwt((ll, lh, hl, hh), original_shape=channel_1024_uint8.shape)
        mse = float(np.mean((channel_f64 - recon) ** 2))
        assert mse < 1e-20, f"DWT roundtrip uint8 MSE terlalu besar: {mse:.2e}"

    def test_dwt_inverse_shape_preserved(self, channel_1024):
        """Shape output inverse DWT sama dengan input asli."""
        ll, lh, hl, hh = apply_haar_dwt(channel_1024)
        recon = inverse_haar_dwt((ll, lh, hl, hh), original_shape=channel_1024.shape)
        assert recon.shape == channel_1024.shape, (
            f"Shape rekonstruksi {recon.shape} ≠ asli {channel_1024.shape}"
        )

    def test_dwt_invalid_level(self, channel_1024):
        """ValueError untuk level < 1."""
        with pytest.raises(ValueError):
            apply_haar_dwt(channel_1024, level=0)

    def test_subband_energy_positive(self, channel_1024):
        """Energi sub-band harus positif."""
        subbands = apply_haar_dwt(channel_1024)
        energies = calculate_subband_energy(subbands)
        assert energies["energy_total"] > 0
        assert energies["energy_LL"] > 0

    def test_subband_energy_percentages_sum_100(self, channel_1024):
        """Persentase energi seluruh sub-band harus berjumlah ~100%."""
        subbands = apply_haar_dwt(channel_1024)
        energies = calculate_subband_energy(subbands)
        total_pct = (
            energies["percent_LL"]
            + energies["percent_LH"]
            + energies["percent_HL"]
            + energies["percent_HH"]
        )
        assert abs(total_pct - 100.0) < 1e-8, f"Total persentase energi = {total_pct:.8f}"

    def test_ll_dominates_energy(self, channel_1024):
        """LL harus mendominasi energi (> 50% untuk citra natural)."""
        subbands = apply_haar_dwt(channel_1024)
        energies = calculate_subband_energy(subbands)
        assert energies["percent_LL"] > 50.0, (
            f"LL energy = {energies['percent_LL']:.2f}% (diharapkan > 50%)"
        )

    def test_inverse_dwt_invalid_input(self):
        """TypeError untuk input bukan 4 elemen."""
        with pytest.raises(TypeError):
            inverse_haar_dwt((np.ones((512, 512)),))

    def test_inverse_dwt_non_2d_subband(self):
        """ValueError jika sub-band bukan 2D."""
        ll = np.ones((512, 512))
        lh = np.ones((512,))  # 1D — salah
        hl = np.ones((512, 512))
        hh = np.ones((512, 512))
        with pytest.raises(ValueError):
            inverse_haar_dwt((ll, lh, hl, hh))


# ===========================================================================
# B. Test DCT Transform
# ===========================================================================

class TestDCTTransform:

    def test_divide_into_blocks_shape(self, ll_512):
        """LL 512×512 harus menghasilkan 64×64 blok."""
        blocks = divide_into_blocks(ll_512, block_size=8)
        assert len(blocks) == 64, f"Jumlah baris blok = {len(blocks)}, diharapkan 64"
        assert len(blocks[0]) == 64, f"Jumlah kolom blok = {len(blocks[0])}, diharapkan 64"

    def test_divide_into_blocks_total(self, ll_512):
        """Total blok dari LL 512×512 harus 4.096."""
        blocks = divide_into_blocks(ll_512, block_size=8)
        total = sum(len(row) for row in blocks)
        assert total == 4096, f"Total blok = {total}, diharapkan 4096"

    def test_divide_into_blocks_size(self, ll_512):
        """Setiap blok harus berukuran 8×8."""
        blocks = divide_into_blocks(ll_512, block_size=8)
        for i in range(len(blocks)):
            for j in range(len(blocks[i])):
                assert blocks[i][j].shape == (8, 8), (
                    f"Blok [{i}][{j}] shape = {blocks[i][j].shape}"
                )

    def test_divide_into_blocks_no_overlap(self, ll_512):
        """Verifikasi blok pertama dan terakhir tidak overlap — nilai sudut."""
        blocks = divide_into_blocks(ll_512, block_size=8)
        assert np.allclose(blocks[0][0], ll_512[:8, :8])
        assert np.allclose(blocks[63][63], ll_512[504:512, 504:512])

    def test_divide_incompatible_size(self):
        """ValueError untuk dimensi yang tidak habis dibagi block_size."""
        arr = np.ones((513, 512), dtype=np.float64)
        with pytest.raises(ValueError):
            divide_into_blocks(arr, block_size=8)

    def test_dct_roundtrip_single_block(self):
        """DCT → inverse DCT pada satu blok harus menghasilkan MSE < 1e-25."""
        rng = np.random.default_rng(seed=10)
        block = rng.uniform(0, 255, (8, 8)).astype(np.float64)
        coeffs = apply_dct(block)
        recon = inverse_dct(coeffs)
        mse = float(np.mean((block - recon) ** 2))
        assert mse < 1e-25, f"DCT roundtrip MSE = {mse:.2e}"

    def test_apply_dct_shape(self):
        """Output DCT harus memiliki shape sama dengan input."""
        block = np.ones((8, 8), dtype=np.float64)
        coeffs = apply_dct(block)
        assert coeffs.shape == (8, 8)

    def test_apply_dct_invalid_shape(self):
        """ValueError untuk blok yang bukan 8×8 (saat block_size=8)."""
        block = np.ones((7, 8), dtype=np.float64)
        with pytest.raises(ValueError):
            apply_dct(block, block_size=8)

    def test_dct_blocks_roundtrip(self, ll_512):
        """DCT seluruh blok → inverse DCT → rekonstruksi LL dengan MSE < 1e-20."""
        dct_blocks = apply_dct_blocks(ll_512)
        ll_recon = inverse_dct_blocks(dct_blocks)
        min_h = min(ll_512.shape[0], ll_recon.shape[0])
        min_w = min(ll_512.shape[1], ll_recon.shape[1])
        mse = float(np.mean((ll_512[:min_h, :min_w] - ll_recon[:min_h, :min_w]) ** 2))
        assert mse < 1e-20, f"DCT blocks roundtrip MSE = {mse:.2e}"

    def test_dct_blocks_count(self, ll_512):
        """apply_dct_blocks harus menghasilkan 64×64 struktur."""
        dct_blocks = apply_dct_blocks(ll_512)
        assert len(dct_blocks) == 64
        assert len(dct_blocks[0]) == 64


# ===========================================================================
# C. Test Selected Coefficients
# ===========================================================================

class TestSelectedCoefficients:

    def test_all_blocks_coefficients_shape(self, dct_blocks_512):
        """4.096 blok → koefisien posisi (2,3) → shape (64,64)."""
        selected = get_selected_coefficients(dct_blocks_512, position=(2, 3))
        assert selected.shape == (64, 64), f"Shape = {selected.shape}"

    def test_all_blocks_coefficients_total(self, dct_blocks_512):
        """Total koefisien terpilih = 4.096."""
        selected = get_selected_coefficients(dct_blocks_512, position=(2, 3))
        assert selected.size == 4096

    def test_embedding_coefficients_shape_32x32(self, dct_blocks_512):
        """1.024 blok embedding (raster) → koefisien reshape → (32,32)."""
        all_coeff = get_selected_coefficients(dct_blocks_512, position=(2, 3))
        # Ambil 1.024 pertama (raster order): baris 0..15 × 64 kolom = 16×64=1024
        # Reshape ke (32,32) untuk kompatibilitas dengan watermark
        block_indices = _get_embedding_block_indices(64, 64, 1024)
        emb_flat = np.array([all_coeff[gi, gj] for gi, gj in block_indices])
        emb_32x32 = emb_flat.reshape(32, 32)
        assert emb_32x32.shape == (32, 32)
        assert emb_32x32.size == 1024

    def test_coeff_position_consistent(self, dct_blocks_512):
        """Koefisien pada posisi (2,3) harus sesuai dengan nilai aktual blok."""
        selected = get_selected_coefficients(dct_blocks_512, position=(2, 3))
        # Verifikasi 5 blok pertama
        for gi in range(5):
            for gj in range(5):
                expected = dct_blocks_512[gi][gj][2, 3]
                assert selected[gi, gj] == expected, (
                    f"Koefisien [{gi}][{gj}] tidak konsisten: "
                    f"{selected[gi, gj]} ≠ {expected}"
                )

    def test_coeff_position_configurable(self, dct_blocks_512):
        """Posisi koefisien harus dapat dikonfigurasi."""
        for pos in [(0, 1), (1, 0), (3, 4), (5, 6)]:
            selected = get_selected_coefficients(dct_blocks_512, position=pos)
            assert selected.shape == (64, 64), f"Shape salah untuk posisi {pos}"
            assert selected[0, 0] == dct_blocks_512[0][0][pos[0], pos[1]]

    def test_coeff_out_of_range(self, dct_blocks_512):
        """IndexError untuk posisi di luar blok 8×8."""
        with pytest.raises(IndexError):
            get_selected_coefficients(dct_blocks_512, position=(8, 0))


# ===========================================================================
# D. Test Replacement
# ===========================================================================

class TestCoeffReplacement:

    def test_only_selected_changed(self, dct_blocks_512):
        """Hanya koefisien posisi (2,3) di blok terpilih yang berubah."""
        block_indices = _get_embedding_block_indices(64, 64, 1024)
        dummy = np.zeros(1024, dtype=np.float64)
        new_blocks = replace_selected_coefficients(
            dct_blocks_512, dummy, block_indices, position=(2, 3)
        )
        # Periksa: koefisien posisi (2,3) di blok terpilih = 0.0
        for gi, gj in block_indices[:10]:
            assert new_blocks[gi][gj][2, 3] == 0.0, (
                f"Koefisien [{gi}][{gj}][2,3] = {new_blocks[gi][gj][2,3]} ≠ 0.0"
            )
        # Periksa: koefisien LAIN di blok yang sama tidak berubah
        gi0, gj0 = block_indices[0]
        orig_block = dct_blocks_512[gi0][gj0].copy()
        new_block = new_blocks[gi0][gj0]
        for r in range(8):
            for c in range(8):
                if (r, c) != (2, 3):
                    assert orig_block[r, c] == new_block[r, c], (
                        f"Koefisien non-target [{r},{c}] berubah: "
                        f"{orig_block[r,c]} → {new_block[r,c]}"
                    )

    def test_non_embedding_blocks_unchanged(self, dct_blocks_512):
        """Blok di luar block_indices harus identik."""
        block_indices = _get_embedding_block_indices(64, 64, 1024)
        dummy = np.ones(1024, dtype=np.float64) * 999.0
        new_blocks = replace_selected_coefficients(
            dct_blocks_512, dummy, block_indices, position=(2, 3)
        )
        # Blok (20, 0) tidak ada dalam 1.024 blok pertama (gi < 16)
        gi_test, gj_test = 20, 0
        assert np.allclose(dct_blocks_512[gi_test][gj_test], new_blocks[gi_test][gj_test]), (
            f"Blok [{gi_test}][{gj_test}] berubah padahal bukan blok embedding."
        )

    def test_replacement_mismatch_raises(self, dct_blocks_512):
        """ValueError jika jumlah koefisien ≠ jumlah blok."""
        block_indices = _get_embedding_block_indices(64, 64, 1024)
        dummy_wrong = np.zeros(500, dtype=np.float64)  # salah, harusnya 1024
        with pytest.raises(ValueError):
            replace_selected_coefficients(
                dct_blocks_512, dummy_wrong, block_indices, position=(2, 3)
            )

    def test_replacement_invalid_index(self, dct_blocks_512):
        """IndexError untuk indeks blok di luar grid."""
        block_indices = [(100, 0)]  # di luar grid 64×64
        dummy = np.array([0.0])
        with pytest.raises(IndexError):
            replace_selected_coefficients(
                dct_blocks_512, dummy, block_indices, position=(2, 3)
            )

    def test_original_blocks_not_mutated(self, dct_blocks_512):
        """replace_selected_coefficients tidak boleh mengubah dct_blocks asli (deep copy)."""
        orig_val = dct_blocks_512[0][0][2, 3]
        block_indices = [(0, 0)]
        replace_selected_coefficients(
            dct_blocks_512, np.array([999.0]), block_indices, position=(2, 3)
        )
        assert dct_blocks_512[0][0][2, 3] == orig_val, (
            "dct_blocks asli termodifikasi — seharusnya deep copy!"
        )


# ===========================================================================
# E. Test Hybrid DWT-DCT Pipeline
# ===========================================================================

class TestHybridPipeline:

    def test_prepare_embedding_coeff_shape(self, channel_1024):
        """prepare_embedding_coefficients menghasilkan koefisien (32,32)."""
        coeff, ctx = prepare_embedding_coefficients(channel_1024)
        assert coeff.shape == (32, 32), f"Shape koefisien = {coeff.shape}"
        assert coeff.size == 1024

    def test_prepare_embedding_coeff_dtype(self, channel_1024):
        """Koefisien embedding harus float64."""
        coeff, ctx = prepare_embedding_coefficients(channel_1024)
        assert coeff.dtype == np.float64

    def test_transform_context_keys(self, channel_1024):
        """transform_context harus mengandung semua kunci yang diperlukan."""
        required_keys = {
            "channel_original", "channel_shape", "ll", "lh", "hl", "hh",
            "dct_blocks", "grid_shape", "block_indices", "block_size",
            "coeff_position", "watermark_shape", "n_embedding",
            "wavelet", "level", "mode", "block_strategy", "ll_shape",
        }
        _, ctx = prepare_embedding_coefficients(channel_1024)
        missing = required_keys - set(ctx.keys())
        assert not missing, f"Key hilang di transform_context: {missing}"

    def test_hybrid_roundtrip_mse(self, channel_1024):
        """Pipeline hybrid roundtrip harus menghasilkan MSE < 1e-20."""
        result = run_transform_roundtrip(channel_1024)
        mse = result["hybrid_roundtrip"]["mse"]
        assert mse < 1e-20, f"Hybrid roundtrip MSE = {mse:.2e}"

    def test_dwt_roundtrip_mse(self, channel_1024):
        """DWT roundtrip harus menghasilkan MSE < 1e-20."""
        result = run_transform_roundtrip(channel_1024)
        mse = result["dwt_roundtrip"]["mse"]
        assert mse < 1e-20, f"DWT roundtrip MSE = {mse:.2e}"

    def test_dct_roundtrip_mse(self, channel_1024):
        """DCT roundtrip harus menghasilkan MSE < 1e-20."""
        result = run_transform_roundtrip(channel_1024)
        mse = result["dct_roundtrip"]["mse"]
        assert mse < 1e-20, f"DCT roundtrip MSE = {mse:.2e}"

    def test_roundtrip_output_shape(self, channel_1024):
        """Dimensi output roundtrip = dimensi input."""
        result = run_transform_roundtrip(channel_1024)
        assert result["channel_shape"] == channel_1024.shape

    def test_roundtrip_n_dct_blocks(self, channel_1024):
        """Jumlah blok DCT harus 4.096 untuk kanal 1024×1024."""
        result = run_transform_roundtrip(channel_1024)
        assert result["n_dct_blocks"] == 4096, (
            f"n_dct_blocks = {result['n_dct_blocks']}, diharapkan 4096"
        )

    def test_reconstruct_output_shape(self, channel_1024):
        """reconstruct_from_embedding_coefficients menghasilkan shape yang sama dengan input."""
        _, ctx = prepare_embedding_coefficients(channel_1024)
        dummy_mod = np.zeros((32, 32), dtype=np.float64)
        recon = reconstruct_from_embedding_coefficients(ctx, dummy_mod)
        assert recon.shape == channel_1024.shape, (
            f"Shape rekonstruksi = {recon.shape}, diharapkan {channel_1024.shape}"
        )

    def test_reconstruct_invalid_coeff_size(self, channel_1024):
        """ValueError jika modified_coefficients memiliki ukuran salah."""
        _, ctx = prepare_embedding_coefficients(channel_1024)
        with pytest.raises(ValueError):
            reconstruct_from_embedding_coefficients(ctx, np.zeros(500))

    def test_coefficient_replacement_test_runs(self, channel_1024):
        """run_coefficient_replacement_test harus berjalan tanpa error."""
        result = run_coefficient_replacement_test(channel_1024)
        assert result["is_dummy_test"] is True
        assert result["coeff_changed"] is True
        assert "reconstruction_metrics" in result


# ===========================================================================
# F. Test Enam Kanal
# ===========================================================================

class TestSixChannels:
    """
    Setiap kanal diuji secara independen menggunakan array dummy.
    Tidak ada konversi warna di dalam modul transformasi.
    """

    def _make_uint8_channel(self, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed=seed)
        return rng.integers(0, 256, (1024, 1024), dtype=np.uint8)

    def _make_float64_channel(self, seed: int, low: float, high: float) -> np.ndarray:
        rng = np.random.default_rng(seed=seed)
        return rng.uniform(low, high, (1024, 1024)).astype(np.float64)

    @pytest.mark.parametrize("channel_name,seed", [
        ("R", 10), ("G", 11), ("B", 12)
    ])
    def test_rgb_channel_prepare(self, channel_name, seed):
        """Kanal R, G, B (uint8) dapat diproses tanpa error."""
        ch = self._make_uint8_channel(seed)
        coeff, ctx = prepare_embedding_coefficients(ch)
        assert coeff.shape == (32, 32), f"Kanal {channel_name}: shape salah {coeff.shape}"
        assert coeff.dtype == np.float64

    @pytest.mark.parametrize("channel_name,seed,low,high", [
        ("Y", 20, 0.0, 255.0),
        ("Cb", 21, 0.5, 255.5),
        ("Cr", 22, 0.5, 255.5),
    ])
    def test_ycbcr_channel_prepare(self, channel_name, seed, low, high):
        """Kanal Y, Cb, Cr (float64) dapat diproses tanpa error."""
        ch = self._make_float64_channel(seed, low, high)
        coeff, ctx = prepare_embedding_coefficients(ch)
        assert coeff.shape == (32, 32), f"Kanal {channel_name}: shape salah {coeff.shape}"

    @pytest.mark.parametrize("channel_name,seed", [
        ("R", 10), ("G", 11), ("B", 12)
    ])
    def test_rgb_channel_roundtrip(self, channel_name, seed):
        """Roundtrip pipeline untuk kanal RGB."""
        ch = self._make_uint8_channel(seed)
        result = run_transform_roundtrip(ch)
        assert result["hybrid_roundtrip"]["mse"] < 1e-20, (
            f"Kanal {channel_name} roundtrip MSE = {result['hybrid_roundtrip']['mse']:.2e}"
        )

    @pytest.mark.parametrize("channel_name,seed,low,high", [
        ("Y", 20, 0.0, 255.0),
        ("Cb", 21, 16.0, 240.0),
        ("Cr", 22, 16.0, 240.0),
    ])
    def test_ycbcr_channel_roundtrip(self, channel_name, seed, low, high):
        """Roundtrip pipeline untuk kanal YCbCr."""
        ch = self._make_float64_channel(seed, low, high)
        result = run_transform_roundtrip(ch)
        assert result["hybrid_roundtrip"]["mse"] < 1e-20, (
            f"Kanal {channel_name} roundtrip MSE = {result['hybrid_roundtrip']['mse']:.2e}"
        )


# ===========================================================================
# G. Test Blind Extraction
# ===========================================================================

class TestBlindExtraction:

    def test_extraction_shape(self, channel_1024):
        """extract_dct_coefficients menghasilkan array (32,32)."""
        extracted = extract_dct_coefficients(channel_1024)
        assert extracted.shape == (32, 32)
        assert extracted.dtype == np.float64

    def test_extraction_does_not_need_context(self, channel_1024):
        """Extraction hanya memerlukan kanal dan parameter, bukan transform_context."""
        # Ini adalah blind extraction — tidak ada context yang diberikan
        extracted = extract_dct_coefficients(channel_1024)
        assert extracted.shape == (32, 32)

    def test_extraction_consistent_with_embedding(self, channel_1024):
        """Koefisien yang diekstrak dari kanal asli = koefisien embedding asli."""
        # Siapkan embedding coefficients
        orig_coeff, ctx = prepare_embedding_coefficients(channel_1024)
        # Ekstrak secara blind dari kanal yang SAMA
        extracted = extract_dct_coefficients(channel_1024)
        # Harus identik
        assert np.allclose(orig_coeff, extracted, atol=1e-10), (
            f"Koefisien embedding ≠ koefisien extraction. "
            f"Max diff = {np.max(np.abs(orig_coeff - extracted)):.2e}"
        )

    def test_extraction_after_embedding(self, channel_1024):
        """
        Setelah embedding dengan dummy coefficients, extraction harus mendekati
        modified_coefficients (ada error numerik kecil dari DCT ↔ IDCT).
        """
        orig_coeff, ctx = prepare_embedding_coefficients(channel_1024)
        # Gunakan dummy yang berbeda dari asli
        rng = np.random.default_rng(seed=99)
        dummy = rng.uniform(
            orig_coeff.min(), orig_coeff.max(), (32, 32)
        ).astype(np.float64)

        # Rekonstruksi dengan dummy
        channel_modified = reconstruct_from_embedding_coefficients(ctx, dummy)
        # Ekstrak dari kanal hasil rekonstruksi
        extracted_after = extract_dct_coefficients(channel_modified)

        # Koefisien yang diekstrak harus mendekati dummy (error numerik DCT ↔ IDCT kecil)
        max_diff = float(np.max(np.abs(extracted_after - dummy)))
        assert max_diff < 1e-8, (
            f"Extracted coefficients setelah embedding: max diff = {max_diff:.2e}"
        )

    def test_extraction_invalid_input(self):
        """TypeError untuk input bukan ndarray."""
        with pytest.raises(TypeError):
            extract_dct_coefficients([[1, 2], [3, 4]])

    def test_extraction_non_2d(self):
        """ValueError untuk input 3D."""
        with pytest.raises(ValueError):
            extract_dct_coefficients(np.ones((64, 64, 3)))


# ===========================================================================
# H. Test Statistik
# ===========================================================================

class TestStatistics:

    def test_array_statistics_basic(self, channel_1024):
        """calculate_array_statistics mengembalikan semua field yang diperlukan."""
        stats = calculate_array_statistics(channel_1024, name="test_channel")
        required_keys = {"name", "shape", "dtype", "n_elements", "min", "max",
                         "mean", "median", "std", "variance"}
        assert required_keys.issubset(set(stats.keys()))
        assert stats["n_elements"] == channel_1024.size
        assert stats["min"] <= stats["mean"] <= stats["max"]

    def test_array_statistics_values_correct(self):
        """Statistik harus akurat (diuji dengan array yang diketahui nilainya)."""
        arr = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
        stats = calculate_array_statistics(arr)
        assert stats["min"] == 1.0
        assert stats["max"] == 4.0
        assert abs(stats["mean"] - 2.5) < 1e-12
        assert abs(stats["median"] - 2.5) < 1e-12
        # std populasi = sqrt(((1-2.5)² + (2-2.5)² + (3-2.5)² + (4-2.5)²) / 4) = sqrt(1.25)
        assert abs(stats["std"] - np.sqrt(1.25)) < 1e-12

    def test_array_statistics_empty_raises(self):
        """ValueError untuk array kosong."""
        with pytest.raises(ValueError):
            calculate_array_statistics(np.array([]))

    def test_dwt_statistics_subband_keys(self, channel_1024):
        """calculate_dwt_statistics mengembalikan kunci LL, LH, HL, HH, summary."""
        subbands = apply_haar_dwt(channel_1024)
        stats = calculate_dwt_statistics(subbands)
        for key in ("LL", "LH", "HL", "HH", "summary"):
            assert key in stats, f"Kunci '{key}' tidak ada dalam dwt_statistics"

    def test_dwt_statistics_energy_fields(self, channel_1024):
        """calculate_dwt_statistics harus mengandung field energy dan percent_energy."""
        subbands = apply_haar_dwt(channel_1024)
        stats = calculate_dwt_statistics(subbands)
        for sb in ("LL", "LH", "HL", "HH"):
            assert "energy" in stats[sb], f"{sb}: field 'energy' tidak ada"
            assert "percent_energy" in stats[sb], f"{sb}: field 'percent_energy' tidak ada"

    def test_dct_statistics_runs(self, dct_blocks_512):
        """calculate_dct_statistics berjalan tanpa error."""
        emb_coeff = np.zeros((32, 32), dtype=np.float64)
        stats = calculate_dct_statistics(dct_blocks_512, selected_coefficients=emb_coeff)
        assert "all_coefficients" in stats
        assert stats["n_blocks"] == 4096

    def test_export_statistics_csv(self, channel_1024, tmp_path):
        """export_statistics_csv menghasilkan file CSV yang valid."""
        subbands = apply_haar_dwt(channel_1024)
        ll, lh, hl, hh = subbands
        dct_blocks = apply_dct_blocks(ll)
        emb_coeff, ctx = prepare_embedding_coefficients(channel_1024)
        roundtrip = run_transform_roundtrip(channel_1024)

        hybrid_stats = calculate_hybrid_statistics(
            channel=channel_1024,
            channel_name="R_test",
            coefficients=subbands,
            dct_blocks=dct_blocks,
            selected_coefficients=emb_coeff,
            n_embedding=1024,
            reconstruction_metrics=roundtrip["hybrid_roundtrip"],
        )

        output_path = tmp_path / "test_stats_R.csv"
        result_path = export_statistics_csv(hybrid_stats, output_path=output_path)
        assert result_path.exists(), f"File CSV tidak ditemukan: {result_path}"
        assert result_path.stat().st_size > 0, "File CSV kosong"

    def test_export_dwt_statistics_csv(self, channel_1024, tmp_path):
        """export_dwt_statistics_csv menghasilkan file CSV yang valid dengan 4 baris."""
        subbands = apply_haar_dwt(channel_1024)
        dwt_stats = calculate_dwt_statistics(subbands)
        output_path = tmp_path / "test_dwt_stats.csv"
        result_path = export_dwt_statistics_csv(dwt_stats, channel_name="G_test",
                                                 output_path=output_path)
        assert result_path.exists()
        import csv
        with open(result_path, "r") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 4, f"Jumlah baris CSV = {len(rows)}, diharapkan 4 (LL/LH/HL/HH)"

    def test_statistics_values_are_actual(self, channel_1024):
        """Statistik harus dari data aktual, bukan placeholder."""
        stats = calculate_array_statistics(channel_1024)
        # Nilai mean harus mendekati 127.5 untuk data uniform[0,255]
        assert 100 < stats["mean"] < 155, (
            f"Mean = {stats['mean']:.2f} — tidak masuk akal untuk data uniform[0,255]"
        )
        # std tidak boleh 0 untuk data acak
        assert stats["std"] > 10.0, f"Std = {stats['std']:.4f} terlalu kecil"
