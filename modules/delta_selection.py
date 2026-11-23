"""
delta_selection.py - Eksperimen pendahuluan pemilihan delta (Δ) QIM, Solusi A "dua gerbang"
(Package 04).

TUJUAN
    Memilih satu nilai Δ untuk eksperimen utama dari tiga kandidat
    (0,5 x, 1 x, 2 x baseline = config.QIM_DELTA), pada SATU host dan SATU watermark.

ATURAN KEPUTUSAN (ditetapkan sebelum melihat hasil)
    Gerbang 1 - kelayakan (semua harus terpenuhi, pada keenam channel):
        * BER tanpa serangan = 0, dihitung setelah channel watermarked dibulatkan
          ke uint8 (seperti citra yang benar-benar disimpan);
        * PSNR channel terburuk >= PSNR_MINIMAL_DB (default 40 dB);
        * (opsional) SSIM channel terburuk >= SSIM_MINIMAL (default: tidak dipakai).
    Gerbang 2 - ketahanan, hanya untuk kandidat yang lolos Gerbang 1:
        skor = rata-rata dari [BER JPEG 70, BER Gaussian 0,001], masing-masing dirata-
        ratakan pada keenam channel (Gaussian juga pada JUMLAH_SEED seed).
        Skor terendah menang. Kandidat yang skornya berselisih <= TOLERANSI_SERI dari
        yang terbaik dianggap seri, dan di antara yang seri dipilih Δ TERKECIL.
    Jika tidak ada kandidat yang lolos Gerbang 1, TIDAK ada Δ yang dipilih (tidak
    dipaksakan).

CATATAN METODOLOGIS
    * Ambang kualitas (40 dB) adalah konvensi, bukan hasil ukur; nilainya
      menentukan hasil pemilihan dan perlu disepakati kelompok.
    * Hasil hanya berlaku untuk host dan watermark yang diuji. Sebut hasilnya
      "Δ terpilih berdasarkan konfigurasi dan hasil eksperimen ini", bukan Δ optimal.
    * PSNR dihitung pada channel watermarked float64 (efek embedding murni) terhadap
      channel asli. PSNR dan SSIM memakai modules.evaluation (Tahap 2).
    * BER memakai compute_extraction_statistics() milik Package 03.

Menjalankan (dari folder root proyek):
    python -m modules.delta_selection
    python -m modules.delta_selection --host 4.2.03.png --watermark logo.png --save
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

import config
from modules.attack_simulation import gaussian_noise, jpeg_compression
from modules.color_conversion import get_six_channels
from modules.evaluation import calculate_psnr, calculate_ssim
from modules.hybrid_dwt_dct import (
    extract_dct_coefficients,
    prepare_embedding_coefficients,
    reconstruct_from_embedding_coefficients,
)
from modules.image_loader import (
    list_host_images,
    list_watermark_images,
    load_host_image,
    load_watermark_image,
)
from modules.image_statistics import save_rows_csv
from modules.preprocessing import preprocess_host, preprocess_watermark
from modules.qim_embedding import embed_watermark_qim
from modules.qim_extraction import extract_watermark_qim
from modules.watermark_statistics import compute_extraction_statistics

# ---------------------------------------------------------------------------
# Parameter eksperimen (satu tempat; ubah di sini bila kelompok menyepakati nilai lain)
# ---------------------------------------------------------------------------
FAKTOR_KANDIDAT: Sequence[float] = (0.5, 1.0, 2.0)   # x config.QIM_DELTA
PSNR_MINIMAL_DB: float = 40.0                          # ambang Gerbang 1 (konvensi)
SSIM_MINIMAL: Optional[float] = None                   # None = SSIM hanya dilaporkan
JPEG_QUALITY: int = 70                                 # serangan ringan 1
GAUSSIAN_VARIANCE: float = 0.001                       # serangan ringan 2 (skala [0,1])
JUMLAH_SEED: int = 10                                  # ulangan untuk Gaussian
SEED_AWAL: int = 0                                     # seed ke-k = SEED_AWAL + k
TOLERANSI_SERI: float = 0.02                           # selisih skor yang dianggap seri

# Nama kunci pada ringkasan per kandidat (dipakai pilih_delta dan tes)
KUNCI_DELTA = "delta"
KUNCI_PSNR = "psnr_terburuk"
KUNCI_SSIM = "ssim_terburuk"
KUNCI_BER0 = "ber_tanpa_serangan_maks"
KUNCI_SKOR = "skor_serangan"


# ===========================================================================
# Fungsi bantu metrik
# ===========================================================================

# PSNR dan SSIM memakai modules.evaluation (calculate_psnr, calculate_ssim).

def _ber(watermark_original: np.ndarray, watermark_recovered: np.ndarray) -> float:
    """BER dari Package 03 (compute_extraction_statistics)."""
    stats = compute_extraction_statistics(watermark_recovered, watermark_original)
    return float(stats["ber"])


def _extract(channel: np.ndarray, delta: float, shape) -> np.ndarray:
    """Extraction Package 02-03: channel 2D -> watermark biner."""
    coefficients = extract_dct_coefficients(channel)
    recovered, _ = extract_watermark_qim(coefficients, shape, delta)
    return recovered


# ===========================================================================
# Evaluasi satu kandidat
# ===========================================================================

def evaluate_candidate(
    channels: Dict[str, np.ndarray],
    watermark: np.ndarray,
    delta: float,
    jpeg_quality: int = JPEG_QUALITY,
    gaussian_variance: float = GAUSSIAN_VARIANCE,
    n_seeds: int = JUMLAH_SEED,
    seed_start: int = SEED_AWAL,
) -> List[Dict]:
    """
    Menjalankan embedding Δ=`delta` pada keenam channel lalu mengukur kualitas dan
    ketahanan ringan. Satu baris hasil per channel.

    Alur per channel (memakai fungsi Package 02-03 apa adanya):
        prepare_embedding_coefficients -> embed_watermark_qim ->
        reconstruct_from_embedding_coefficients -> bulatkan ke uint8 ->
        (a) extraction tanpa serangan, (b) JPEG, (c) Gaussian (n_seeds seed).
    Seed yang sama dipakai untuk semua channel agar perbandingan berpasangan.

    Returns:
        List[dict] dengan kunci: delta, channel, psnr, ssim, ber_tanpa_serangan,
        ber_jpeg, ber_gaussian.
    """
    shape = tuple(watermark.shape)
    rows: List[Dict] = []
    for name, original in channels.items():
        coefficients, context = prepare_embedding_coefficients(original)
        modified, _ = embed_watermark_qim(coefficients, watermark, delta)
        watermarked = reconstruct_from_embedding_coefficients(context, modified)  # float64
        base = np.clip(np.rint(watermarked), 0, 255).astype(np.uint8)

        ber_gaussian = float(np.mean([
            _ber(watermark, _extract(
                gaussian_noise(base, variance=gaussian_variance, seed=seed_start + k),
                delta, shape))
            for k in range(n_seeds)
        ]))
        rows.append({
            "delta": float(delta),
            "channel": name,
            "psnr": calculate_psnr(original, watermarked),
            "ssim": calculate_ssim(original, watermarked),
            "ber_tanpa_serangan": _ber(watermark, _extract(base, delta, shape)),
            "ber_jpeg": _ber(watermark, _extract(jpeg_compression(base, jpeg_quality), delta, shape)),
            "ber_gaussian": ber_gaussian,
        })
    return rows


def summarize_candidate(rows: List[Dict]) -> Dict:
    """Meringkas baris per-channel milik satu kandidat menjadi satu dict ringkasan."""
    ber_jpeg = float(np.mean([r["ber_jpeg"] for r in rows]))
    ber_gauss = float(np.mean([r["ber_gaussian"] for r in rows]))
    return {
        KUNCI_DELTA: rows[0]["delta"],
        KUNCI_PSNR: float(min(r["psnr"] for r in rows)),
        KUNCI_SSIM: float(min(r["ssim"] for r in rows)),
        KUNCI_BER0: float(max(r["ber_tanpa_serangan"] for r in rows)),
        "ber_jpeg_rata2": ber_jpeg,
        "ber_gaussian_rata2": ber_gauss,
        KUNCI_SKOR: (ber_jpeg + ber_gauss) / 2.0,
    }


# ===========================================================================
# Aturan keputusan (fungsi murni, mudah diuji)
# ===========================================================================

def pilih_delta(
    ringkasan: List[Dict],
    psnr_minimal: float = PSNR_MINIMAL_DB,
    ssim_minimal: Optional[float] = SSIM_MINIMAL,
    toleransi_seri: float = TOLERANSI_SERI,
) -> Dict:
    """
    Menerapkan Gerbang 1 dan Gerbang 2 pada ringkasan kandidat.

    Args:
        ringkasan     : list dict per kandidat, minimal berisi kunci KUNCI_DELTA,
                        KUNCI_PSNR, KUNCI_SSIM, KUNCI_BER0, KUNCI_SKOR.
        psnr_minimal  : ambang PSNR channel terburuk (dB).
        ssim_minimal  : ambang SSIM channel terburuk, atau None (tidak dipakai).
        toleransi_seri: selisih skor dari yang terbaik yang masih dianggap seri.

    Returns:
        dict: {"terpilih": Δ atau None, "rincian": [dict per kandidat berisi
        'lolos_gerbang1', 'alasan_gugur', 'seri_terbaik'], "catatan": str}
    """
    if not ringkasan:
        raise ValueError("ringkasan kandidat kosong")

    rincian: List[Dict] = []
    for item in ringkasan:
        alasan = []
        if item[KUNCI_BER0] != 0.0:
            alasan.append(f"BER tanpa serangan {item[KUNCI_BER0]:.4f} > 0")
        if item[KUNCI_PSNR] < psnr_minimal:
            alasan.append(f"PSNR terburuk {item[KUNCI_PSNR]:.2f} dB < {psnr_minimal:g} dB")
        if ssim_minimal is not None and item[KUNCI_SSIM] < ssim_minimal:
            alasan.append(f"SSIM terburuk {item[KUNCI_SSIM]:.4f} < {ssim_minimal:g}")
        rincian.append({**item, "lolos_gerbang1": not alasan,
                        "alasan_gugur": "; ".join(alasan), "seri_terbaik": False})

    lolos = [r for r in rincian if r["lolos_gerbang1"]]
    if not lolos:
        return {"terpilih": None, "rincian": rincian,
                "catatan": "Tidak ada kandidat yang lolos Gerbang 1; tidak ada Δ yang dipilih."}

    terbaik = min(r[KUNCI_SKOR] for r in lolos)
    seri = [r for r in lolos if r[KUNCI_SKOR] <= terbaik + toleransi_seri]
    for r in seri:
        r["seri_terbaik"] = True
    terpilih = min(r[KUNCI_DELTA] for r in seri)
    catatan = (f"{len(lolos)} kandidat lolos Gerbang 1; skor terbaik {terbaik:.4f}; "
               f"{len(seri)} kandidat berselisih <= {toleransi_seri:g}; dipilih Δ terkecil di antaranya.")
    return {"terpilih": float(terpilih), "rincian": rincian, "catatan": catatan}


# ===========================================================================
# Orkestrasi
# ===========================================================================

def run_delta_selection(
    host_name: Optional[str] = None,
    watermark_name: Optional[str] = None,
    factors: Sequence[float] = FAKTOR_KANDIDAT,
    base_delta: Optional[float] = None,
) -> Dict:
    """
    Menjalankan seluruh eksperimen pemilihan Δ pada satu host dan satu watermark.

    Args:
        host_name     : nama file di dataset/host/ (None = citra pertama).
        watermark_name: nama file di dataset/watermark/ (None = citra pertama).
        factors       : pengali baseline untuk kandidat (default 0,5; 1; 2).
        base_delta    : baseline Δ (None = config.QIM_DELTA).

    Returns:
        dict berisi: host, watermark, baseline, kandidat (list Δ), baris_channel,
        ringkasan, keputusan (hasil pilih_delta).
    """
    hosts = list_host_images()
    watermarks = list_watermark_images()
    if host_name is None:
        if not hosts:
            raise FileNotFoundError(f"Tidak ada citra host di {config.DATASET_HOST_DIR}")
        host_name = hosts[0].name
    if watermark_name is None:
        if not watermarks:
            raise FileNotFoundError(f"Tidak ada watermark di {config.DATASET_WATERMARK_DIR}")
        watermark_name = watermarks[0].name

    baseline = float(config.QIM_DELTA if base_delta is None else base_delta)
    if baseline <= 0 or any(f <= 0 for f in factors):
        raise ValueError("baseline Δ dan semua faktor harus > 0")
    candidates = [baseline * f for f in factors]

    host = preprocess_host(load_host_image(host_name))
    watermark = preprocess_watermark(load_watermark_image(watermark_name))
    channels = get_six_channels(host)

    all_rows: List[Dict] = []
    summary: List[Dict] = []
    for delta in candidates:
        rows = evaluate_candidate(channels, watermark, delta)
        all_rows.extend(rows)
        summary.append(summarize_candidate(rows))

    return {
        "host": host_name, "watermark": watermark_name, "baseline": baseline,
        "kandidat": candidates, "baris_channel": all_rows, "ringkasan": summary,
        "keputusan": pilih_delta(summary),
    }


def print_report(result: Dict) -> None:
    """Mencetak tabel ringkasan dan keputusan ke layar."""
    print(f"Host: {result['host']} | Watermark: {result['watermark']} | "
          f"baseline Δ = {result['baseline']:g}")
    print(f"Aturan: Gerbang 1 = BER tanpa serangan 0 & PSNR terburuk >= {PSNR_MINIMAL_DB:g} dB; "
          f"Gerbang 2 = skor (JPEG {JPEG_QUALITY} + Gaussian {GAUSSIAN_VARIANCE:g}) terendah, "
          f"seri <= {TOLERANSI_SERI:g} -> Δ terkecil\n")
    header = (f"{'Δ':>6} | {'PSNR min':>8} | {'SSIM min':>8} | {'BER0 maks':>9} | "
              f"{'BER JPEG':>8} | {'BER Gauss':>9} | {'Skor':>6} | Gerbang 1")
    print(header)
    print("-" * len(header))
    for r in result["keputusan"]["rincian"]:
        status = "lolos" if r["lolos_gerbang1"] else f"GUGUR ({r['alasan_gugur']})"
        print(f"{r[KUNCI_DELTA]:6.1f} | {r[KUNCI_PSNR]:8.2f} | {r[KUNCI_SSIM]:8.4f} | "
              f"{r[KUNCI_BER0]:9.4f} | {r['ber_jpeg_rata2']:8.3f} | {r['ber_gaussian_rata2']:9.3f} | "
              f"{r[KUNCI_SKOR]:6.3f} | {status}")
    decision = result["keputusan"]
    print()
    if decision["terpilih"] is None:
        print("Keputusan: tidak ada Δ terpilih.")
    else:
        print(f"Keputusan: Δ terpilih = {decision['terpilih']:g} "
              "(berdasarkan konfigurasi dan hasil eksperimen ini, bukan Δ optimal).")
    print(decision["catatan"])


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Titik masuk command line."""
    parser = argparse.ArgumentParser(description="Pemilihan Δ QIM dengan Solusi A (dua gerbang).")
    parser.add_argument("--host", default=None, help="nama file host di dataset/host/")
    parser.add_argument("--watermark", default=None, help="nama file watermark di dataset/watermark/")
    parser.add_argument("--save", action="store_true",
                        help="simpan CSV ke config.OUTPUT_METRICS_DIR (delta_selection_*.csv)")
    args = parser.parse_args(argv)

    result = run_delta_selection(args.host, args.watermark)
    print_report(result)
    if args.save:
        out_dir = Path(config.OUTPUT_METRICS_DIR)
        p1 = save_rows_csv(result["baris_channel"], out_dir / "delta_selection_channels.csv")
        summary_rows = [{k: v for k, v in r.items()} for r in result["keputusan"]["rincian"]]
        p2 = save_rows_csv(summary_rows, out_dir / "delta_selection_summary.csv")
        print(f"\nDisimpan: {p1}\n          {p2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())