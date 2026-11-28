"""
config.py - Konfigurasi bersama proyek watermarking hybrid DWT-DCT.

SATU-SATUNYA sumber parameter untuk Anggota 1. Modul lain sebaiknya
mengimpor nilai dari sini (mis. config.WATERMARK_SIZE), bukan menulis ulang.
Semua path bersifat relatif terhadap lokasi file ini (bukan path absolut).
"""
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- PATH
PROJECT_ROOT = Path(__file__).resolve().parent

DATASET_HOST_DIR = PROJECT_ROOT / "dataset" / "host"
DATASET_WATERMARK_DIR = PROJECT_ROOT / "dataset" / "watermark"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_METRICS_DIR = OUTPUT_DIR / "metrics"   # CSV statistik
OUTPUT_FIGURES_DIR = OUTPUT_DIR / "figures"   # gambar visualisasi
OUTPUT_VISUAL_DIR = OUTPUT_DIR / "visual_results"  # gambar visual tahapan eksperimen

# ---------------------------------------------------------------- INPUT
SUPPORTED_EXTENSIONS = (".png", ".jpg", ".jpeg")   # huruf besar/kecil diabaikan

# Konvensi internal: SEMUA citra berwarna disimpan sebagai RGB (bukan BGR).
COLOR_ORDER = "RGB"
HOST_DTYPE = np.uint8          # host RGB: uint8, rentang [0, 255]
YCBCR_DTYPE = np.float64       # host YCbCr: float64, TIDAK dibulatkan

RGB_CHANNELS = ("R", "G", "B")
YCBCR_CHANNELS = ("Y", "Cb", "Cr")                 # urutan Y, Cb, Cr (BUKAN YCrCb)
ALL_CHANNELS = RGB_CHANNELS + YCBCR_CHANNELS

# ------------------------------------------------------------ WATERMARK
WATERMARK_SIZE = (32, 32)      # (tinggi, lebar) - kesepakatan kelompok
WATERMARK_KEEP_ASPECT = True           # True: pad putih ke bujur sangkar agar rasio aspek terjaga
WATERMARK_INTERPOLATION = "area"       # "area" | "linear" | "cubic" | "nearest"
WATERMARK_THRESHOLD_METHOD = "otsu"    # "otsu" | "fixed"
WATERMARK_FIXED_THRESHOLD = 127        # dipakai jika method == "fixed" (piksel > nilai => putih)
WATERMARK_WHITE_IS_ONE = True          # True: putih -> 1, hitam -> 0
WATERMARK_BINARY_VALUES = (0, 1)       # representasi biner internal

# ------------------------------------------- INFORMASI UNTUK CEK KOMPATIBILITAS
# Hanya dipakai oleh check_transform_compatibility() sebagai nilai default.
# Keputusan akhir ada di Anggota 2 (DWT/DCT) dan Anggota Embedding.
DWT_LEVEL = 1
DCT_BLOCK_SIZE = 8

# ------------------------------------------------------- QIM (Package 03)
# Quantization step untuk QIM embedding dan extraction.
# Nilai ini HARUS identik antara embedding dan extraction.
# Nilai lebih besar → watermark lebih robust, kualitas citra lebih rendah.
# Delta 60.0 dipilih sebagai kompromi kualitas citra (~47 dB) dan robustness
# (Delta 80.0 lebih tangguh pada noise/filtering, namun PSNR turun ke ~44.7 dB).
QIM_DELTA = 60.0