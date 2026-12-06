# Analisis Performa Watermarking Citra Digital Berbasis Hybrid DWT-DCT-QIM pada Ruang Warna RGB dan YCbCr

Proyek penelitian akademik Pengolahan Citra Digital (PCD) untuk mengevaluasi dan membandingkan performa *blind digital image watermarking* berbasis transformasi **Hybrid Haar Discrete Wavelet Transform (DWT)** dan **Discrete Cosine Transform (DCT)** dengan kuantisasi **Uniform Scalar Quantization Index Modulation (QIM)** pada enam kanal warna: **RGB** (`R`, `G`, `B`) dan **YCbCr** (`Y`, `Cb`, `Cr`).

**Anggota Kelompok:**
1. **Besty Mega Fauziah** [L0124007]
2. **Deoshi Anessah Zheren Areja** [L0124009]
3. **Syifa Qurrota Salsabila** [L0124032]
4. **Alifa Fitra Faiha** [L0124036]

---

## Daftar Isi

- [1. Gambaran Umum](#1-gambaran-umum)
- [2. Metode dan Alur Sistem](#2-metode-dan-alur-sistem)
- [3. Konfigurasi Eksperimen](#3-konfigurasi-eksperimen)
- [4. Struktur Direktori](#4-struktur-direktori)
- [5. Persyaratan Sistem](#5-persyaratan-sistem)
- [6. Instalasi dan Persiapan](#6-instalasi-dan-persiapan)
- [7. Cara Menjalankan Program](#7-cara-menjalankan-program)
- [8. Metrik Evaluasi](#8-metrik-evaluasi)
- [9. Hasil dan Output](#9-hasil-dan-output)
- [10. Pengujian dan Validasi](#10-pengujian-dan-validasi)
- [11. Batasan Sistem](#11-batasan-sistem)
- [12. Referensi](#12-referensi)

---

## 1. Gambaran Umum

Pemilihan ruang warna dan kanal pembawa memengaruhi keseimbangan antara kualitas visual citra ber-watermark (*imperceptibility*) dan ketahanan watermark terhadap gangguan pemrosesan (*robustness*). Program ini mengimplementasikan pipeline eksperimen end-to-end untuk menguji kinerja enam kanal warna secara terpisah (`R`, `G`, `B`, `Y`, `Cb`, `Cr`) dengan metode penyisipan identik berbasis **Hybrid DWT-DCT-QIM**.

**Tujuan program:**
- Mengukur *imperceptibility* hasil penyisipan watermark pada masing-masing kanal pembawa menggunakan **PSNR** dan **SSIM**.
- Mengukur *robustness* hasil ekstraksi *blind* menggunakan **NCC** dan **BER** baik pada kondisi tanpa serangan (*No Attack*) maupun setelah empat jenis serangan pengolahan citra.
- Membandingkan performa antarkanal dalam ruang warna RGB, dalam ruang warna YCbCr, serta lintas kedua ruang warna.

**Ruang lingkup eksperimen utama:**
- 1 citra host (`dataset/host/4.2.03.png`, 512 × 512 RGB) dan 1 citra watermark (`dataset/watermark/logo.png`, diproses menjadi biner 32 × 32).
- 6 kanal warna × 9 kondisi pengujian (1 *No Attack* + 8 variasi serangan) × 1 pengulangan per skenario = **54 skenario eksperimen**.
- Selain eksperimen utama ($\Delta = 60.0$), tersedia modul **Delta Selection** terisolasi sebagai eksperimen pendukung untuk membandingkan kandidat $\Delta \in \{40, 60, 80\}$.

---

## 2. Metode dan Alur Sistem

Alur pemrosesan pada `main.py` dan `modules/experiment_runner.py` berjalan sebagai berikut:

1. **Pemuatan dan Preprocessing (`image_loader.py`, `preprocessing.py`)**
   - Citra host dibaca sebagai array RGB `uint8` berukuran `512 × 512 × 3` tanpa perubahan ukuran atau normalisasi piksel.
   - Citra watermark dikonversi ke grayscale, diberi padding putih simetris untuk menjaga rasio aspek menjadi persegi, di-resize menjadi `32 × 32` piksel menggunakan interpolasi `cv2.INTER_AREA`, lalu dibinarisasi dengan metode Otsu (`{0, 1}`, dengan piksel terang bernilai `1`), menghasilkan `1.024` bit watermark.

2. **Konversi Ruang Warna dan Pemisahan Enam Kanal (`color_conversion.py`)**
   - Kanal `R`, `G`, `B` dipisahkan langsung dari citra RGB sebagai matriks 2D `uint8`.
   - Citra RGB dikonversi ke YCbCr (koefisien ITU-R BT.601 *full-range*) dalam presisi `float64` tanpa pembulatan, lalu dipisahkan menjadi kanal `Y`, `Cb`, dan `Cr`.

3. **Dekomposisi Haar DWT Level 1 (`dwt_haar.py`)**
   - Setiap kanal pembawa dikonversi ke `float64` dan didekomposisi menggunakan Haar DWT level 1 dengan `mode="periodization"`, menghasilkan empat subband berukuran `256 × 256`: `LL`, `LH`, `HL`, dan `HH`.
   - Penyisipan hanya dilakukan pada subband aproksimasi `LL`, sedangkan `LH`, `HL`, dan `HH` disimpan untuk rekonstruksi.

4. **Transformasi DCT-II Blok `8 × 8` dan Seleksi Koefisien (`dct_transform.py`, `hybrid_dwt_dct.py`)**
   - Subband `LL` (`256 × 256`) dibagi menjadi kisi `32 × 32` blok *non-overlapping* berukuran `8 × 8` (`1.024` blok).
   - Setiap blok ditransformasikan dengan DCT-II 2D (`norm="ortho"`), lalu koefisien frekuensi menengah pada indeks `(2, 3)` (berbasis 0) diambil secara berurutan (*raster scan*) untuk membentuk matriks koefisien `32 × 32`.

5. **Penyisipan Bit Menggunakan Uniform Scalar QIM (`qim_embedding.py`)**
   - Setiap koefisien terpilih $x$ disisipi 1 bit watermark $b \in \{0, 1\}$ menggunakan *dither modulation* QIM:
     $$x' = \Delta \cdot \left\lfloor \frac{x}{\Delta} + 0.5 - \frac{b}{2} \right\rfloor + b \cdot \frac{\Delta}{2}$$
     dengan nilai default eksperimen utama $\Delta = 60.0$.

6. **Rekonstruksi Citra dan Pembentukan Kanal `base_u8` (`hybrid_dwt_dct.py`, `experiment_runner.py`)**
   - Koefisien `(2, 3)` pada tiap blok DCT diganti dengan $x'$, kemudian dikembalikan ke domain spasial melalui IDCT-II 2D dan IDWT Haar menggunakan subband `LH`, `HL`, `HH` asli.
   - Nilai *imperceptibility* per kanal (`PSNR_channel`, `SSIM_channel`) dihitung dari kanal asli vs kanal hasil rekonstruksi `float64`.
   - Selanjutnya kanal hasil rekonstruksi dibulatkan dan di-*clip* ke `[0, 255]` (`uint8`, `base_u8`) sebagai kanal ber-watermark yang digunakan untuk skenario *No Attack* dan seluruh simulasi serangan.

7. **Simulasi Serangan (`attack_simulation.py`)**
   - Pada skenario *With Attack*, setiap jenis dan parameter serangan diterapkan secara independen pada salinan kanal `base_u8` (`uint8` 2D).

8. **Ekstraksi Watermark Secara *Blind* (`hybrid_dwt_dct.py`, `qim_extraction.py`)**
   - Ekstraksi tidak memerlukan citra host asli maupun watermark asli.
   - Kanal uji (baik `base_u8` pada *No Attack* maupun kanal terserang pada *With Attack*) melalui proses Haar DWT level 1, DCT-II `8 × 8` pada subband `LL`, dan pengambilan koefisien `(2, 3)`.
   - Bit watermark diekstraksi dengan memetakan koefisien teramati $y$ ke kisi kuantisasi terdekat:
     $$\hat{b} = \left\lfloor \frac{y}{\Delta / 2} \right\rceil \bmod 2$$

---

## 3. Konfigurasi Eksperimen

### A. Eksperimen Utama

Parameter eksperimen utama didefinisikan secara terpusat di [config.py](config.py) dan [modules/experiment_runner.py](modules/experiment_runner.py):

| Komponen | Parameter | Nilai Default |
|---|---|---|
| **Citra Host** | File & ukuran | `4.2.03.png` (`512 × 512`, RGB `uint8`) |
| **Citra Watermark** | File & ukuran biner | `logo.png` $\rightarrow$ `32 × 32` piksel (`1.024` bit, `{0, 1}`) |
| **Preprocessing Watermark** | Padding, resize, binarisasi | Aspect-ratio white padding, `area` (`INTER_AREA`), `otsu` (`white_is_one=True`) |
| **Kanal Diuji** | RGB & YCbCr | `R, G, B, Y, Cb, Cr` (6 kanal independen) |
| **DWT** | Wavelet, level, boundary | Haar, level `1`, mode `periodization` (subband `LL` `256 × 256`) |
| **DCT** | Tipe, norm, blok, posisi | DCT-II 2D (`norm="ortho"`), blok `8 × 8`, posisi `(2, 3)` |
| **QIM** | Quantization step ($\Delta$) | `60.0` (identik pada embedding & ekstraksi) |
| **Kondisi Uji** | Total kondisi per kanal | `9` kondisi (`1` *No Attack* + `8` variasi serangan) |
| **Gaussian Noise** | `variance` (acak, berseri seed) | `0.001`, `0.005` |
| **Salt and Pepper** | `amount` (acak, berseri seed) | `0.01`, `0.03` |
| **JPEG Compression** | `quality` (deterministik) | `50`, `20` (mode grayscale 2D per kanal) |
| **Median Filtering** | `kernel_size` (deterministik) | `3`, `5` (`3 × 3` dan `5 × 5`) |
| **Pengulangan & Seed** | `n_repeats` & `base_seed` | `1` ulangan per kondisi; `base_seed = 42` (CRC32 + `SeedSequence`) |
| **Total Skenario** | Jumlah baris hasil default | **54 skenario** (6 *No Attack* + 48 *With Attack*) |

### B. Eksperimen Tambahan: Pemilihan QIM Delta (`Delta Selection`)

Modul [modules/delta_selection.py](modules/delta_selection.py) menyediakan eksperimen pendukung terpisah untuk mengevaluasi *trade-off* nilai $\Delta$ tanpa mengubah konfigurasi ataupun file hasil eksperimen utama:
- **Mode grid penuh (default):** Menguji 3 kandidat `Δ = (40, 60, 80)` × 6 kanal × 9 kondisi = **162 kombinasi** menggunakan `run_all_experiments()` dengan `base_seed = 42` dan `n_repeats = 1`, lalu menyimpannya ke direktori terisolasi `outputs/delta_selection/`.

---

## 4. Struktur Direktori

```text
PCD-C-4/
├── .vscode/
│   └── settings.json
├── dataset/
│   ├── host/
│   │   └── 4.2.03.png                  # Citra host default (512x512 RGB)
│   └── watermark/
│       └── logo.png                    # Citra watermark sumber
├── modules/
│   ├── __init__.py
│   ├── image_loader.py                 # Pemuatan & normalisasi citra ke RGB uint8
│   ├── preprocessing.py                # Validasi host & preprocessing watermark (32x32 biner)
│   ├── color_conversion.py             # Konversi RGB <-> YCbCr (BT.601) & pemisahan 6 kanal
│   ├── image_statistics.py             # Statistik dasar citra dan ekspor baris CSV
│   ├── dwt_haar.py                     # Haar DWT level 1 (LL, LH, HL, HH) & IDWT
│   ├── dct_transform.py                # Pembagian blok 8x8, DCT-II/IDCT-II, seleksi koefisien
│   ├── hybrid_dwt_dct.py               # Pipeline transformasi hybrid & rekonstruksi kanal
│   ├── transform_statistics.py         # Statistik energi subband DWT & koefisien DCT
│   ├── qim_embedding.py                # Penyisipan watermark biner dengan Uniform Scalar QIM
│   ├── qim_extraction.py               # Ekstraksi blind watermark dengan Uniform Scalar QIM
│   ├── watermark_statistics.py         # Statistik perubahan koefisien & akurasi/BER
│   ├── delta_selection.py              # Eksperimen pendukung pemilihan QIM Delta (162 kombinasi)
│   ├── attack_simulation.py            # Simulasi Gaussian, Salt & Pepper, JPEG, dan Median
│   ├── evaluation.py                   # Perhitungan PSNR, SSIM, NCC (ZNCC), dan BER
│   ├── experiment_runner.py            # Orkestrasi eksperimen utama (54 skenario default)
│   ├── report_generator.py             # Agregasi CSV ringkasan, grafik PNG, dan laporan teks
│   └── visual_manager.py               # Penyimpanan aset visual tahapan, manifest JSON, & index.html
├── outputs/
│   ├── metrics/                        # CSV hasil mentah, checkpoint JSONL, ringkasan CSV & teks
│   ├── figures/                        # Grafik perbandingan PSNR, SSIM, NCC, BER (.png)
│   ├── visual_results/                 # Aset gambar tahapan, visual_manifest.json, dan index.html
│   └── delta_selection/                # Hasil terisolasi eksperimen Delta Selection (4 berkas)
├── tests/
│   ├── __init__.py
│   ├── test_attack.py                  # Unit test simulasi serangan
│   ├── test_delta_selection.py         # Unit test seleksi delta (aturan dua gerbang & agregasi)
│   ├── test_evaluation.py              # Unit test PSNR, SSIM, NCC, BER
│   ├── test_experiment_runner.py       # Unit test orkestrasi runner & derivasi seed
│   ├── test_generator.py               # Unit test agregasi CSV, grafik, & ringkasan teks
│   ├── test_package02.py               # Unit test DWT, DCT, dan pipeline hybrid DWT-DCT
│   ├── test_qim_embedding.py           # Unit test QIM embedding
│   ├── test_qim_extraction.py          # Unit test QIM blind extraction
│   ├── test_visual_manager.py          # Unit test penyimpanan aset visual, manifest, & HTML viewer
│   └── test_watermark_statistics.py    # Unit test statistik embedding & ekstraksi watermark
├── .gitignore                          # Pengecualian cache Python, pytest, & environment lokal
├── config.py                           # Konfigurasi parameter dan path terpusat
├── main.py                             # Entry point utama pipeline penelitian
├── requirements.txt                    # Daftar dependensi library Python
└── README.md                           # Dokumentasi utama proyek
```

---

## 5. Persyaratan Sistem

- **Python**: Versi `3.10` atau lebih baru (terverifikasi berjalan pada Python `3.10.6`).
- **Sistem Operasi**: Windows, macOS, atau Linux.
- **Dependensi Library** (sesuai `requirements.txt`):
  - `numpy>=1.24`
  - `opencv-python>=4.8`
  - `matplotlib>=3.7`
  - `pytest>=7.4`
  - `scipy>=1.10`
  - `PyWavelets>=1.4`
  - `pandas>=1.5`
  - `scikit-image>=0.19`
  - `Pillow>=9.0`

---

## 6. Instalasi dan Persiapan

1. **Buka atau Clone Direktori Proyek**:
   ```bash
   git clone <url-repositori>
   cd PCD-C-4
   ```

2. **Buat dan Aktifkan Virtual Environment (Disarankan)**:
   - **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```
   - **Linux / macOS:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Instal Dependensi**:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. **Pastikan File Input Tersedia**:
   - Citra host berada di `dataset/host/4.2.03.png`.
   - Citra watermark berada di `dataset/watermark/logo.png`.
   - Format file yang didukung oleh `image_loader.py` adalah `.png`, `.jpg`, dan `.jpeg`.

---

## 7. Cara Menjalankan Program

Seluruh perintah dijalankan dari direktori root proyek (`PCD-C-4/`).

### 1. Menjalankan Eksperimen Utama (`main.py`)

Menjalankan preprocessing, embedding pada 6 kanal, 9 kondisi pengujian per kanal (**54 skenario default**), penyusunan laporan statistik + grafik, serta pembuatan aset visual dan viewer HTML:

```bash
python main.py
```

Opsi CLI yang tersedia pada `main.py`:
- `--repeats <int>`: Jumlah ulangan serangan acak (default: `1`).
- `--delta <float>`: Quantization step QIM $\Delta$ (default: `60.0` dari `config.QIM_DELTA`).
- `--seed <int>`: Seed dasar untuk serangan stokastik (default: `42`).
- `--output-dir <path>`: Direktori induk penyimpanan hasil (default: `outputs/`).
- `--no-visuals`: Menonaktifkan penyimpanan berkas gambar visual dan HTML di `visual_results/`.

Contoh menjalankan dengan output ke folder terpisah tanpa gambar visual:
```bash
python main.py --no-visuals --output-dir outputs/custom_run
```

**Output yang dihasilkan:** file CSV & ringkasan teks di `outputs/metrics/`, grafik PNG di `outputs/figures/`, serta aset gambar dan viewer di `outputs/visual_results/`.

### 2. Menjalankan Eksperimen Delta Selection (`modules/delta_selection.py`)

Untuk menjalankan eksperimen perbandingan kandidat $\Delta$ pada layar:
```bash
python -m modules.delta_selection
```

Untuk menyimpan hasilnya ke `outputs/delta_selection/` (otomatis membuat subdirektori `run_YYYYMMDD_HHMMSS` jika berkas sebelumnya sudah ada agar tidak menimpa):
```bash
python -m modules.delta_selection --save
```

Opsi CLI yang tersedia pada `modules/delta_selection.py`:
- `--host <nama_file>`: Nama file host di `dataset/host/` (default: `4.2.03.png`).
- `--watermark <nama_file>`: Nama file watermark di `dataset/watermark/` (default: `logo.png`).
- `--deltas <d1 d2 ...>`: Daftar kandidat $\Delta$ (default: `40 60 80`).
- `--seed <int>`: Seed dasar serangan stokastik (default: `42`).
- `--repeats <int>`: Jumlah ulangan serangan acak (default: `1`).
- `--output-dir <path>`: Direktori output terisolasi (default: `outputs/delta_selection`). Dilarang mengarah ke `outputs/metrics/`.
- `--save`: Menyimpan 4 artefak output (`delta_selection_channels.csv`, `delta_selection_summary.csv`, `experiment_config.json`, `experiment_report.md`).

### 3. Menjalankan Experiment Runner Mandiri (`modules/experiment_runner.py`)

Menjalankan eksperimen tanpa menghasilkan tabel ringkasan/grafik dari `report_generator.py`:
```bash
python -m modules.experiment_runner --checkpoint outputs/metrics/checkpoint.jsonl
```
Opsi CLI: `--repeats`, `--seed`, `--delta`, `--checkpoint`.

### 4. Membuat Ulang Laporan & Grafik dari Checkpoint/CSV (`modules/report_generator.py`)

Menyusun ulang CSV ringkasan, grafik PNG, dan `experiment_summary.txt` dari file `.csv` atau `.jsonl` yang sudah ada (tanpa menjalankan ulang eksperimen):
```bash
python -m modules.report_generator --input outputs/metrics/checkpoint.jsonl
```
Opsi CLI: `--input` (wajib, `.csv` atau `.jsonl`) dan `--output-dir` (opsional, default lokasi pada `config.py`).

### 5. Membuka Visual Viewer Interaktif

Setelah `main.py` selesai (tanpa `--no-visuals`), buka berkas berikut langsung di browser tanpa memerlukan web server:
```text
outputs/visual_results/index.html
```

---

## 8. Metrik Evaluasi

Implementasi metrik terdapat pada [modules/evaluation.py](modules/evaluation.py):

1. **PSNR (*Peak Signal-to-Noise Ratio*, dB)**
   - Menggunakan `DATA_RANGE = 255.0` yang seragam untuk seluruh kanal agar perbandingan antar-ruang warna sebanding (`inf` jika MSE = 0).
   - `PSNR_channel` (*No Attack*): mengukur kemiripan kanal host asli terhadap kanal hasil rekonstruksi `float64`.
   - `PSNR_attack` (*With Attack*): mengukur kemiripan kanal host asli terhadap kanal setelah embedding dan serangan (mencerminkan total distorsi).
   - `PSNR_rgb` (*No Attack*): metrik tambahan pada citra RGB `uint8` utuh; tidak dipakai untuk peringkat antar-kanal karena distorsi 1 kanal RGB tersebar atas tiga kanal saat menghitung MSE RGB.

2. **SSIM (*Structural Similarity Index*)**
   - Dihitung melalui `skimage.metrics.structural_similarity` dengan `data_range=255.0` dan ukuran window default `7 × 7`.
   - `SSIM_channel` diukur pada kondisi *No Attack* dan `SSIM_attack` pada kondisi *With Attack* terhadap kanal host asli.

3. **NCC (*Zero-Mean Normalized Cross-Correlation* / Korelasi Pearson)**
   - Dihitung antara watermark biner asli (`32 × 32`) dan watermark hasil ekstraksi pada rentang `[-1, 1]`. Nilai `1.0` menunjukkan korelasi sempurna; jika salah satu array konstan dan tidak identik, hasilnya `NaN`.

4. **BER (*Bit Error Rate*)**
   - Menghitung proporsi bit watermark yang salah terhadap total `1.024` bit pada rentang `[0, 1]`. Nilai `0.0` menandakan seluruh bit berhasil diekstraksi tanpa kesalahan.

---

## 9. Hasil dan Output

### A. Output Eksperimen Utama (`outputs/`)

| Direktori | File | Keterangan |
|---|---|---|
| `outputs/metrics/` | `experiment_results.csv` | Data lengkap 54 skenario eksperimen utama |
| `outputs/metrics/` | `checkpoint.jsonl` | Log baris eksperimen dalam format JSON Lines |
| `outputs/metrics/` | `summary_no_attack.csv` | Ringkasan *imperceptibility* & ekstraksi *No Attack* per kanal |
| `outputs/metrics/` | `summary_with_attack.csv` | Statistik NCC, BER, PSNR/SSIM pasca-serangan per kombinasi serangan |
| `outputs/metrics/` | `summary_by_attack.csv` | Agregasi NCC dan BER lintas parameter per jenis serangan |
| `outputs/metrics/` | `experiment_summary.txt` | Laporan deskriptif teks otomatis dari `report_generator.py` |
| `outputs/metrics/` | `analysis_summary.md`, `channel_comparison_analysis.md` | Catatan analisis teks tambahan atas hasil eksperimen ($\Delta=60$, $n=1$) |
| `outputs/figures/` | `psnr_comparison.png`, `ssim_comparison.png` | Grafik batang PSNR dan SSIM *No Attack* antar-kanal |
| `outputs/figures/` | `ncc_attack_comparison.png`, `ber_attack_comparison.png` | Grafik 4-panel NCC dan BER terhadap parameter serangan |
| `outputs/visual_results/` | `original/`, `embedding/`, `attacked/`, `extracted/` | Aset visual tahapan (5 original, 12 embedding, 48 attacked, 54 extracted) |
| `outputs/visual_results/` | `visual_manifest.json`, `index.html` | Katalog metadata visual dan antarmuka HTML standalone |

### B. Output Delta Selection (`outputs/delta_selection/`)

- `delta_selection_channels.csv`: Hasil seluruh 162 skenario (`Δ = 40, 60, 80` × 6 kanal × 9 kondisi).
- `delta_selection_summary.csv`: Agregasi metrik per kandidat $\Delta$ (keseluruhan maupun per kanal).
- `experiment_config.json`: Catatan parameter, versi dependensi, dan konfigurasi eksekusi.
- `experiment_report.md`: Laporan perbandingan *trade-off* antara $\Delta = 40$, $60$, dan $80$.

---

## 10. Pengujian dan Validasi

Seluruh suite unit test berada di folder `tests/` (`pytest`):

```bash
python -m pytest tests/ -v
```

Menjalankan file pengujian tertentu:
```bash
python -m pytest tests/test_package02.py -v
python -m pytest tests/test_qim_embedding.py -v
python -m pytest tests/test_qim_extraction.py -v
python -m pytest tests/test_attack.py -v
python -m pytest tests/test_evaluation.py -v
python -m pytest tests/test_experiment_runner.py -v
python -m pytest tests/test_generator.py -v
python -m pytest tests/test_delta_selection.py -v
python -m pytest tests/test_visual_manager.py -v
python -m pytest tests/test_watermark_statistics.py -v
```

**Status verifikasi terakhir:** seluruh **431 test case** pada 10 berkas uji di `tests/` berhasil dijalankan dengan hasil **`431 passed`** (0 gagal, 0 dilewati; muncul 5 `ReportDataWarning` yang memang disengaja pada skenario uji peringatan di `tests/test_generator.py`).

---

## 11. Batasan Sistem

1. **Satu Citra Host dan Satu Watermark:** Konfigurasi default hanya menguji `4.2.03.png` dan `logo.png`, sehingga generalisasi statistik ke variasi tekstur/citra lain belum diuji.
2. **Penyisipan Kanal Independen:** Keenam kanal (`R, G, B, Y, Cb, Cr`) diuji masing-masing satu kanal per skenario, bukan penyisipan simultan multikanal.
3. **JPEG Per-Kanal Mode Grayscale 8-bit:** `jpeg_compression()` mengompresi kanal 2D `uint8` tunggal dalam mode grayscale (`"L"`), bukan kompresi JPEG RGB 3-kanal utuh dengan *chroma subsampling* 4:2:0.
4. **Pengulangan Tunggal (*Single-Run*):** Nilai default `n_repeats = 1` (dengan seed deterministik berbasis `base_seed = 42`), sehingga serangan acak (Gaussian Noise dan Salt & Pepper) belum melaporkan varians antar-ulangan atau uji signifikansi statistik.
5. **Pengukuran Kualitas Pasca-Serangan dan Checkpoint:** `PSNR_attack`/`SSIM_attack` membandingkan citra kanal asli terhadap citra pasca-serangan (total distorsi embedding dan serangan). Selain itu, `checkpoint.jsonl` dibuka dalam mode tulis ulang (`"w"`) pada awal eksekusi sebagai log progres langsung, bukan fitur *resume*.

---

## 12. Referensi

1. **ITU-R Recommendation BT.601:** *Studio encoding parameters of digital television for standard 4:3 and wide-screen 16:9 aspect ratios* — acuan matriks konversi warna RGB $\leftrightarrow$ YCbCr *full-range*.
2. **Mallat, S. G. (1989):** *A theory for multiresolution signal decomposition: the wavelet representation*, IEEE Transactions on Pattern Analysis and Machine Intelligence — dasar dekomposisi Haar DWT 2D melalui `PyWavelets`.
3. **Ahmed, N., Natarajan, T., & Rao, K. R. (1974):** *Discrete Cosine Transform*, IEEE Transactions on Computers — transformasi blok DCT-II ortonormal.
4. **Chen, B., & Wornell, G. W. (2001):** *Quantization index modulation: A class of provably good methods for digital watermarking and information embedding*, IEEE Transactions on Information Theory — algoritma QIM embedding dan *blind extraction*.
5. **Otsu, N. (1979):** *A threshold selection method from gray-level histograms*, IEEE Transactions on Systems, Man, and Cybernetics — metode binarisasi otomatis citra watermark.
6. **Wang, Z., Bovik, A. C., Sheikh, H. R., & Simoncelli, E. P. (2004):** *Image quality assessment: from error visibility to structural similarity*, IEEE Transactions on Image Processing — metrik SSIM.
