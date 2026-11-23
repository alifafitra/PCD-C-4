"""
test_delta_selection.py - Tes modules/delta_selection.py (Solusi A: dua gerbang).

Menjalankan (dari folder root proyek):
    python -m pytest tests/test_delta_selection.py -v

Aturan keputusan (pilih_delta) diuji dengan angka sintetis agar hasilnya bisa
dihitung manual. Satu tes di akhir menjalankan alur lengkap pada dataset (dilewati
bila dataset tidak ada) dan hanya memeriksa struktur hasil, bukan nilai Δ terpilih.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from modules.delta_selection import (
    KUNCI_BER0,
    KUNCI_DELTA,
    KUNCI_PSNR,
    KUNCI_SKOR,
    KUNCI_SSIM,
    pilih_delta,
    summarize_candidate,
)


def kandidat(delta, psnr=50.0, ssim=0.999, ber0=0.0, skor=0.2):
    return {KUNCI_DELTA: delta, KUNCI_PSNR: psnr, KUNCI_SSIM: ssim, KUNCI_BER0: ber0, KUNCI_SKOR: skor}


def test_gerbang1_menggugurkan_ber_tanpa_serangan_tidak_nol():
    hasil = pilih_delta([kandidat(15, psnr=59, ber0=0.04, skor=0.1), kandidat(30, skor=0.3)])
    rincian = {r[KUNCI_DELTA]: r for r in hasil["rincian"]}
    assert not rincian[15]["lolos_gerbang1"] and "BER" in rincian[15]["alasan_gugur"]
    assert hasil["terpilih"] == 30          # 15 gugur walau skornya lebih baik


def test_gerbang1_menggugurkan_psnr_di_bawah_ambang():
    hasil = pilih_delta([kandidat(30, psnr=38.0, skor=0.1), kandidat(15, psnr=55.0, skor=0.4)])
    assert hasil["terpilih"] == 15
    gugur = [r for r in hasil["rincian"] if not r["lolos_gerbang1"]]
    assert len(gugur) == 1 and "PSNR" in gugur[0]["alasan_gugur"]


def test_psnr_tepat_di_ambang_lolos():
    assert pilih_delta([kandidat(30, psnr=40.0)])["terpilih"] == 30


def test_ssim_hanya_dipakai_bila_ambang_diberikan():
    data = [kandidat(30, ssim=0.95)]
    assert pilih_delta(data)["terpilih"] == 30
    assert pilih_delta(data, ssim_minimal=0.99)["terpilih"] is None


def test_gerbang2_memilih_skor_terendah():
    hasil = pilih_delta([kandidat(15, skor=0.4, ber0=0.0), kandidat(30, skor=0.198), kandidat(60, skor=0.033)])
    assert hasil["terpilih"] == 60


def test_seri_dalam_toleransi_memilih_delta_terkecil():
    # skor terbaik 0.200; 0.215 berselisih 0.015 <= 0.02 -> seri; 0.300 tidak seri
    hasil = pilih_delta([kandidat(60, skor=0.200), kandidat(30, skor=0.215), kandidat(15, skor=0.300)])
    assert hasil["terpilih"] == 30
    seri = {r[KUNCI_DELTA] for r in hasil["rincian"] if r["seri_terbaik"]}
    assert seri == {30, 60}


def test_selisih_tepat_sama_dengan_toleransi_masih_seri():
    hasil = pilih_delta([kandidat(60, skor=0.100), kandidat(30, skor=0.120)], toleransi_seri=0.02)
    assert hasil["terpilih"] == 30


def test_selisih_di_atas_toleransi_tidak_seri():
    hasil = pilih_delta([kandidat(60, skor=0.100), kandidat(30, skor=0.121)], toleransi_seri=0.02)
    assert hasil["terpilih"] == 60


def test_tidak_ada_yang_lolos_tidak_memaksakan_pilihan():
    hasil = pilih_delta([kandidat(15, ber0=0.1), kandidat(30, psnr=30.0)])
    assert hasil["terpilih"] is None
    assert "Tidak ada" in hasil["catatan"]
    assert all(not r["lolos_gerbang1"] for r in hasil["rincian"])


def test_urutan_masukan_tidak_memengaruhi_hasil():
    data = [kandidat(15, ber0=0.04), kandidat(30, skor=0.198), kandidat(60, skor=0.033)]
    assert pilih_delta(data)["terpilih"] == pilih_delta(list(reversed(data)))["terpilih"] == 60


def test_ringkasan_kosong_ditolak():
    with pytest.raises(ValueError):
        pilih_delta([])


def test_pilih_delta_tidak_mengubah_masukan():
    data = [kandidat(30)]
    salinan = [dict(d) for d in data]
    pilih_delta(data)
    assert data == salinan


def test_summarize_candidate_agregasi_per_channel():
    baris = [
        {"delta": 30.0, "channel": "R", "psnr": 53.0, "ssim": 0.999, "ber_tanpa_serangan": 0.0,
         "ber_jpeg": 0.10, "ber_gaussian": 0.30},
        {"delta": 30.0, "channel": "Y", "psnr": 55.0, "ssim": 0.998, "ber_tanpa_serangan": 0.01,
         "ber_jpeg": 0.20, "ber_gaussian": 0.50},
    ]
    s = summarize_candidate(baris)
    assert s[KUNCI_PSNR] == 53.0              # channel terburuk (minimum)
    assert s[KUNCI_SSIM] == 0.998
    assert s[KUNCI_BER0] == 0.01              # maksimum
    assert s["ber_jpeg_rata2"] == pytest.approx(0.15)
    assert s["ber_gaussian_rata2"] == pytest.approx(0.40)
    assert s[KUNCI_SKOR] == pytest.approx((0.15 + 0.40) / 2)


def test_alur_lengkap_struktur_hasil():
    from modules.delta_selection import run_delta_selection
    from modules.image_loader import list_host_images, list_watermark_images

    if not list_host_images() or not list_watermark_images():
        pytest.skip("dataset host/watermark tidak tersedia")
    hasil = run_delta_selection(factors=(1.0,))
    assert len(hasil["kandidat"]) == 1
    assert len(hasil["baris_channel"]) == 6                # enam channel per kandidat
    assert {r["channel"] for r in hasil["baris_channel"]} == {"R", "G", "B", "Y", "Cb", "Cr"}
    assert "terpilih" in hasil["keputusan"]