"""Konfigurasi bersama proyek watermarking hybrid DWT-DCT."""
from pathlib import Path

import numpy as np

# Path
PROJECT_ROOT = Path(__file__).resolve().parent

DATASET_HOST_DIR = PROJECT_ROOT / "dataset" / "host"
DATASET_WATERMARK_DIR = PROJECT_ROOT / "dataset" / "watermark"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_METRICS_DIR = OUTPUT_DIR / "metrics"
OUTPUT_FIGURES_DIR = OUTPUT_DIR / "figures"
OUTPUT_VISUAL_DIR = OUTPUT_DIR / "visual_results"

# Input
SUPPORTED_EXTENSIONS = (".png", ".jpg", ".jpeg")

# Semua citra berwarna disimpan dalam urutan RGB (bukan BGR)
COLOR_ORDER = "RGB"
HOST_DTYPE = np.uint8
YCBCR_DTYPE = np.float64  # Tidak dibulatkan

RGB_CHANNELS = ("R", "G", "B")
YCBCR_CHANNELS = ("Y", "Cb", "Cr")
ALL_CHANNELS = RGB_CHANNELS + YCBCR_CHANNELS

# Watermark
WATERMARK_SIZE = (32, 32)  # (tinggi, lebar)
WATERMARK_KEEP_ASPECT = True
WATERMARK_INTERPOLATION = "area"
WATERMARK_THRESHOLD_METHOD = "otsu"
WATERMARK_FIXED_THRESHOLD = 127
WATERMARK_WHITE_IS_ONE = True
WATERMARK_BINARY_VALUES = (0, 1)

# Transformasi
DWT_LEVEL = 1
DCT_BLOCK_SIZE = 8

# QIM
# Quantization step harus identik antara embedding dan extraction
QIM_DELTA = 60.0