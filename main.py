"""
main.py - Titik masuk utama integrasi dan eksekusi penelitian (PCD-C-4).

Menjalankan seluruh pipeline watermarking end-to-end:
1. Pengecekan dataset host & watermark.
2. Embedding Hybrid DWT-DCT + QIM pada 6 channel (R, G, B, Y, Cb, Cr).
3. Simulasi serangan (Gaussian Noise, Salt & Pepper, JPEG, Median Filtering).
4. Evaluasi imperceptibility (PSNR, SSIM) & robustness (NCC, BER).
5. Penyimpanan otomatis gambar visual tiap tahapan (Original, Embedding, Attacked, Extraction).
6. Pembuatan laporan CSV, visualisasi grafik PNG, dan ringkasan teks.
7. Pembuatan antarmuka visualisasi interaktif (Web Dashboard & Standalone HTML).

Penggunaan:
    python main.py                # eksperimen penuh default (528 baris) + simpan visual
    python main.py --repeats 1    # uji coba cepat (96 baris) + simpan visual
    python main.py --app          # meluncurkan Dashboard Visual Interaktif (Streamlit)
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import config
from modules.experiment_runner import expected_row_count, run_all_experiments
from modules.report_generator import generate_all_reports


def launch_app():
    """Meluncurkan antarmuka visual interaktif Streamlit."""
    app_file = config.PROJECT_ROOT / "app.py"
    print("\nMeluncurkan Dashboard Visual Interaktif Streamlit...")
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(app_file)])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="PCD-C-4: Pipeline Integrasi Watermarking Hybrid DWT-DCT (RGB vs YCbCr)"
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Jumlah ulangan serangan acak (default: 1 untuk 54 baris)",
    )
    parser.add_argument(
        "--delta",
        type=float,
        default=float(config.QIM_DELTA),
        help=f"Quantization step QIM Delta (default: {config.QIM_DELTA})",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed awal reprodusibilitas (default: 42)",
    )
    parser.add_argument(
        "--output-dir",
        default=str(config.OUTPUT_DIR),
        help="Folder penyimpanan keluaran (default: outputs/)",
    )
    parser.add_argument(
        "--no-visuals",
        action="store_true",
        help="Lewati penyimpanan berkas gambar visual tiap tahapan",
    )
    parser.add_argument(
        "--app",
        action="store_true",
        help="Buka langsung Dashboard Visual Interaktif (Streamlit)",
    )
    args = parser.parse_args(argv)

    if args.app:
        launch_app()
        return 0

    output_dir = Path(args.output_dir)
    metrics_dir = output_dir / "metrics"
    figures_dir = output_dir / "figures"
    visual_dir = None if args.no_visuals else (output_dir / "visual_results")
    checkpoint_path = metrics_dir / "checkpoint.jsonl"

    print("=" * 78)
    print("PROYEK PCD-C-4: WATERMARKING CITRA HYBRID DWT-DCT (RGB vs YCbCr)")
    print("=" * 78)
    print(f"Konfigurasi:")
    print(f"  - QIM Delta : {args.delta}")
    print(f"  - Repeats   : {args.repeats}")
    print(f"  - Base Seed : {args.seed}")
    total_expected = expected_row_count(n_repeats=args.repeats)
    print(f"  - Target    : {total_expected} skenario eksperimen")
    print(f"  - Output    : {output_dir}")
    print(f"  - Visuals   : {'Aktif (' + str(visual_dir) + ')' if visual_dir else 'Nonaktif'}")
    print("-" * 78)

    t0 = time.perf_counter()
    print("[1/2] Menjalankan eksperimen embedding, serangan, dan evaluasi...")

    def progress(done: int, total: int, row: dict):
        if done % 44 == 0 or done == total:
            pct = 100.0 * done / total
            status = row.get("status", "unknown")
            print(f"      Progress: {done}/{total} ({pct:.1f}%) - status: {status}")

    rows = run_all_experiments(
        delta=args.delta,
        n_repeats=args.repeats,
        base_seed=args.seed,
        checkpoint_path=checkpoint_path,
        progress=progress,
        raise_on_error=False,
        visual_dir=visual_dir,
    )

    n_failed = sum(1 for r in rows if r["status"] != "success")
    t_exp = time.perf_counter() - t0
    print(f"[1/2] Selesai dalam {t_exp:.1f} detik. Berhasil: {len(rows) - n_failed}/{len(rows)}")

    if n_failed > 0:
        print(f"PERINGATAN: Ditemukan {n_failed} baris gagal.")

    print("\n[2/2] Membuat tabel ringkasan, grafik, dan laporan teks...")
    report = generate_all_reports(rows, output_dir=output_dir)

    print("-" * 78)
    print("HASIL OUTPUT TERSEDIA:")
    print("1. STATISTICAL RESULTS:")
    print(f"   - Data Mentah CSV  : {report['results_csv']}")
    print(f"   - Ringkasan No-Att : {report['summary_no_attack']}")
    print(f"   - Ringkasan Serang : {report['summary_with_attack']}")
    print(f"   - Ringkasan Lintas : {report['summary_by_attack']}")
    print(f"   - Laporan Teks     : {report['summary_text']}")
    print("   - Grafik PNG       :")
    for fig_type, paths in report["figures"].items():
        for p in paths:
            print(f"       * [{fig_type.upper()}] {p}")

    if visual_dir is not None:
        html_dashboard = visual_dir / "index.html"
        print("\n2. VISUAL RESULTS:")
        print(f"   - Direktori Gambar : {visual_dir}")
        print(f"   - Manifest JSON    : {visual_dir / 'visual_manifest.json'}")
        print(f"   - Web Viewer HTML  : {html_dashboard}")
        print("\nCARA MEMBUKA VISUALISASI:")
        print(f"   * Buka langsung file HTML di browser : {html_dashboard}")
        print("   * Buka Dashboard Interaktif Streamlit : python main.py --app")
        print("                                           (atau: streamlit run app.py)")

    print("=" * 78)
    print(f"Pipeline Selesai Sukses dalam {time.perf_counter() - t0:.1f} detik!")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
