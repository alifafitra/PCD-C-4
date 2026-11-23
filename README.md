# Analisis Performa Watermarking Citra Digital Berbasis Hybrid DWT dan DCT pada Ruang Warna RGB dan YCbCr

Proyek penelitian akademik Pengolahan Citra Digital (PCD) untuk menganalisis performa *blind digital image watermarking* menggunakan metode **Hybrid Discrete Wavelet Transform (DWT)** dan **Discrete Cosine Transform (DCT)** dengan kuantisasi **Quantization Index Modulation (QIM)** serta membandingkan performa imperceptibility dan ketahanan (robustness) pada ruang warna **RGB** ($R, G, B$) dan **YCbCr** ($Y, Cb, Cr$).

---

## Anggota Kelompok (PCD-C-4)

1. **Besty Mega Fauziah** [L0124007] 
2. **Deoshi Anessah Zheren Areja** [L0124009] 
3. **Syifa Qurrota Salsabila** [L0124032] 
4. **Alifa Fitra Faiha** [L0124036] 

---

## Struktur Direktori Proyek

```text
PCD-C-4/
│
├── dataset/
│   ├── host/
│   │   └── 4.2.03.png             # Citra host utama (512x512 RGB)
│   └── watermark/
│       └── logo.png               # Citra watermark biner (akan di-resize ke 32x32)
│
├── modules/
│   ├── __init__.py
│   │
│   │  # --- Package 01: Preprocessing & Color Conversion ---
│   ├── image_loader.py            # Pemuatan file citra dari direktori dataset
│   ├── preprocessing.py          # Preprocessing host & watermark (resize 32x32, binarisasi Otsu)
│   ├── color_conversion.py       # Konversi RGB ke YCbCr dan ekstraksi 6 channel pembawa
│   ├── image_statistics.py       # Perhitungan statistik piksel citra dasar
│   │
│   │  # --- Package 02: DWT-DCT Transform & Selection ---
│   ├── dwt_haar.py               # Dekomposisi DWT Haar 1-level (LL, LH, HL, HH) & IDWT
│   ├── dct_transform.py          # Blok DCT 8x8 pada subband LL & IDCT
│   ├── hybrid_dwt_dct.py         # Pipeline seleksi koefisien (2,3) 32x32 & rekonstruksi channel
│   ├── transform_statistics.py   # Statistik energi subband DWT & koefisien DCT
│   │
│   │  # --- Package 03: QIM Embedding & Extraction ---
│   ├── qim_embedding.py          # Penyisipan bit watermark ke koefisien terpilih via QIM
│   ├── qim_extraction.py         # Ekstraksi blind watermark dari koefisien DCT
│   ├── watermark_statistics.py   # Analisis statistik perubahan koefisien & kalkulasi BER
│   ├── delta_selection.py        # Eksperimen pendahuluan pemilihan nilai Delta QIM
│   │
│   │  # --- Package 04: Attack, Evaluation & Reporting ---
│   ├── attack_simulation.py      # Simulasi serangan: Gaussian, Salt & Pepper, JPEG, Median
│   ├── evaluation.py             # Metrik evaluasi: PSNR, SSIM, NCC, BER
│   ├── experiment_runner.py      # Orkestrasi eksperimen 6 channel x seluruh serangan
│   └── report_generator.py       # Agregasi statistik, ekspor CSV, dan visualisasi grafik
│
├── outputs/
│   ├── metrics/                  # Hasil CSV data mentah, ringkasan, dan teks analisis
│   └── figures/                  # Grafik visualisasi PSNR, SSIM, NCC, BER (.png)
│
├── tests/                        # 436 unit tests menyeluruh (pytest)
├── config.py                     # Konfigurasi parameter bersama (Delta, ukuran, path)
├── main.py                       # Titik masuk utama eksekusi pipeline penelitian
├── requirements.txt              # Daftar dependensi library Python
└── README.md
```

---

## Prasyarat Sistem

- **Python**: Versi `3.10` atau lebih baru.
- **Sistem Operasi**: Windows, macOS, atau Linux.

---

## Langkah Instalasi

1. **Clone atau Buka Folder Proyek**:
   Buka terminal di root direktori proyek `PCD-C-4`.

2. **Buat dan Aktifkan Virtual Environment (Disarankan)**:
   - **Windows (PowerShell)**:
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - **Linux / macOS**:
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Instal Seluruh Dependensi**:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

---

## Panduan Penggunaan

### 1. Menjalankan Seluruh Pipeline Eksperimen (Utama)

Untuk menjalankan seluruh rangkaian proses (preprocessing $\rightarrow$ embedding 6 channel $\rightarrow$ simulasi 15 kondisi serangan + no attack $\rightarrow$ evaluasi metrik $\rightarrow$ ekspor tabel dan visualisasi grafik):

```bash
python main.py
```

*Perintah default di atas menjalankan 10 kali repetisi untuk serangan acak (Gaussian dan Salt & Pepper), menghasilkan **528 skenario eksperimen**.*

### 2. Menjalankan Uji Coba Cepat (Pilot Run)

Jika ingin melakukan uji coba cepat tanpa pengulangan (1 ulangan per kondisi, total **54 skenario eksperimen**):

```bash
python main.py --repeats 1
```

Opsi argumen CLI yang tersedia pada `main.py`:
- `--repeats <int>`: Jumlah pengulangan serangan acak (default: `1`, menghasilkan 54 skenario).
- `--delta <float>`: Quantization step QIM $\Delta$ (default: `30.0` sesuai `config.py`).
- `--seed <int>`: Seed dasar reprodusibilitas (default: `42`).
- `--output-dir <path>`: Direktori penyimpanan hasil (default: `outputs/`).
- `--no-visuals`: Lewati penyimpanan berkas gambar visual tiap tahapan.
- `--app`: Meluncurkan Dashboard Visual Interaktif (Streamlit).

### 3. Membuka Antarmuka Visual Interaktif (Visual Results)

Tersedia **dua cara** untuk mengakses antarmuka visual hasil eksperimen:

1. **Dashboard Interaktif Streamlit** (Fitur Lengkap, Filter Interaktif, Metrik Real-time):
   ```bash
   python main.py --app
   # atau
   streamlit run app.py
   ```
2. **Standalone Web Viewer HTML** (Tanpa Membutuhkan Server, Cukup Buka di Browser):
   Buka file berikut langsung di peramban web (Chrome/Edge/Firefox):
   ```text
   outputs/visual_results/index.html
   ```

### 4. Menjalankan Modul Mandiri (CLI Opsional)

Setiap subsistem dirancang secara modular dan dapat dipanggil langsung:

- **Eksperimen Pemilihan Nilai $\Delta$ (Delta Selection)**:
  ```bash
  python -m modules.delta_selection --save
  ```
- **Menjalankan Experiment Runner Saja**:
  ```bash
  python -m modules.experiment_runner --checkpoint outputs/metrics/checkpoint.jsonl
  ```
- **Membuat Ulang Laporan & Grafik dari File Checkpoint**:
  ```bash
  python -m modules.report_generator --input outputs/metrics/checkpoint.jsonl
  ```

---

## Pengujian Otomatis (Unit Testing)

Proyek ini dilengkapi dengan **439 test case** menggunakan `pytest` yang mencakup verifikasi matematis DWT/DCT, pembatasan kuantisasi QIM, simulasi serangan, akurasi metrik, serta konsistensi struktur data dan visual manager:

```bash
python -m pytest tests/ -v
```

Untuk menjalankan pengujian modul tertentu saja:
```bash
python -m pytest tests/test_package02.py -v         # Transformasi DWT-DCT
python -m pytest tests/test_qim_embedding.py -v     # QIM Embedding
python -m pytest tests/test_attack.py -v            # Simulasi Serangan
python -m pytest tests/test_evaluation.py -v        # Metrik Evaluasi
python -m pytest tests/test_visual_manager.py -v    # Visual Manager & Aset Gambar
```

---

## Konfigurasi dan Parameter Penelitian

Parameter default diatur terpusat pada [config.py](file:///d:/SEMESTER5/PCD/PCD-C-4/config.py):

| Komponen | Parameter | Nilai Default |
|---|---|---|
| **Watermark** | Resolusi / Format | $32 \times 32$ piksel, Biner $\{0, 1\}$ |
| **QIM Step** | Delta ($\Delta$) | `30.0` |
| **DWT** | Wavelet & Level | Haar, Level 1 (Subband LL $256 \times 256$) |
| **DCT** | Ukuran Blok & Posisi | Blok $8 \times 8$, Koefisien Frekuensi Menengah $(2, 3)$ |
| **Channel Diuji** | RGB & YCbCr | $R, G, B, Y, Cb, Cr$ (6 channel) |
| **Gaussian Noise** | Variance ($\sigma^2$) | `0.001`, `0.005`, `0.01`, `0.02` |
| **Salt & Pepper** | Amount | `0.01`, `0.03`, `0.05`, `0.10` |
| **JPEG Compression** | Quality Factor ($Q$) | `90`, `70`, `50`, `30` |
| **Median Filtering** | Kernel Size | $3 \times 3$, $5 \times 5$, $7 \times 7$ |

---

## Berkas Luaran Penelitian

Setelah `main.py` selesai dieksekusi, aplikasi menghasilkan dua jenis output:

### 1. Statistical Results (`outputs/metrics/`)
- `experiment_results.csv`: Data mentah seluruh 528 baris eksperimen.
- `summary_no_attack.csv`: Rangkuman imperceptibility (PSNR & SSIM) kondisi tanpa serangan.
- `summary_with_attack.csv`: Rangkuman robustness (NCC & BER: mean, std, min, max) per kondisi serangan.
- `summary_by_attack.csv`: Statistik agregat lintas parameter serangan.
- `experiment_summary.txt`: Laporan deskriptif komprehensif siap kutip.

### 2. Grafik Publikasi (`outputs/figures/`)
- `psnr_comparison.png`: Grafik batang perbandingan PSNR imperceptibility antar-channel.
- `ssim_comparison.png`: Grafik batang perbandingan SSIM imperceptibility antar-channel.
- `ncc_attack_comparison.png`: Grafik garis 4-panel nilai NCC terhadap intensitas serangan.
- `ber_attack_comparison.png`: Grafik garis 4-panel nilai BER terhadap intensitas serangan.

### 3. Visual Results (`outputs/visual_results/`)
- `original/`: Citra host asli dan citra watermark biner asli.
- `embedding/`: Citra ter-watermark untuk seluruh 6 saluran ($R, G, B, Y, Cb, Cr$).
- `attacked/`: 528 citra setelah diberi serangan pemrosesan citra digital.
- `extracted/`: 528 watermark biner hasil ekstraksi aktual dari citra terdistorsi.
- `visual_manifest.json`: Katalog metadata dan pemetaan relasi data eksperimen dengan file gambar.
- `index.html`: Dashboard visual mandiri interaktif dengan filter dinamis dan modal zoom gambar.


### 3. Visual Results (`outputs/visual_results/`)
- `original/`: Citra host asli dan citra watermark biner asli.
- `embedding/`: Citra ter-watermark untuk seluruh 6 saluran ($R, G, B, Y, Cb, Cr$).
- `attacked/`: 528 citra setelah diberi serangan pemrosesan citra digital.
- `extracted/`: 528 watermark biner hasil ekstraksi aktual dari citra terdistorsi.
- `visual_manifest.json`: Katalog metadata dan pemetaan relasi data eksperimen dengan file gambar.
- `index.html`: Dashboard visual mandiri interaktif dengan filter dinamis dan modal zoom gambar.