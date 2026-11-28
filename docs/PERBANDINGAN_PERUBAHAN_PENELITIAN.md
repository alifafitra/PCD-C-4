# PERBANDINGAN PERUBAHAN PENELITIAN — Watermarking Hybrid DWT-DCT-QIM (PCD-C-4)

> **Status Dokumen:** Dokumentasi Perubahan Konfigurasi dan Implementasi  
> **Tanggal Dibuat:** 28 November 2026  
> **Metode Penelusuran:** Git history (6 commit), diff `config.py`, kode aktual, file CSV eksperimen, dan dokumentasi `ALUR_PENELITIAN.md`  
> **Prinsip Dokumentasi:** Setiap pernyataan perubahan didukung bukti konkret. Jika bukti tidak tersedia, dinyatakan secara eksplisit.

---

## 1. Sumber yang Ditelusuri

| Sumber | Ketersediaan | Informasi yang Diperoleh |
|---|---|---|
| Git history (6 commit) | ✅ Tersedia | Urutan penambahan fitur per package; commit message |
| `git diff f5f1349 HEAD -- config.py` | ✅ Tersedia | Perubahan konkret pada `config.py` antar commit |
| `git show ef7e107:config.py` (commit terbaru) | ✅ Tersedia | Konfirmasi Delta QIM = 60.0 di versi terbaru |
| `git show f5f1349:config.py` (commit pkg-02) | ✅ Tersedia | Konfirmasi Delta QIM belum ada di tahap awal |
| `git show f5f1349:ALUR_PENELITIAN.md` | ❌ Tidak tersedia | File belum ada pada commit ini |
| `ALUR_PENELITIAN.md` (versi termodifikasi) | ✅ Tersedia | Referensi ke konfigurasi lama (Δ=30.0, 528 skenario) |
| `outputnew/metrics/experiment_results.csv` | ✅ Tersedia | Konfirmasi konfigurasi final: Δ=60.0, 54 skenario |
| `outputnew/metrics/analysis_summary.md` | ✅ Tersedia | Perbandingan `outputs_v2` (n=5) vs `outputs_v3/outputnew` (n=1) |
| `outputs/` (eksperimen lama) | Tidak dibaca | — |

---

## 2. Riwayat Git — Tahapan Pengembangan

```
ef7e107  Update file                   ← Commit terbaru (working tree)
5d12581  Add package 04                ← Package 04: attack + evaluation + runner
f045866  feat(pkg03): implementasi QIM & Watermark Processing
f5f1349  feat: implementasi Package 02 - Hybrid DWT-DCT
dff9b47  add watermark image
d6158a6  (package-01): implement input and color processing
bcdeedd  Create README.md              ← Commit awal
```

Proyek dikembangkan secara bertahap dalam empat package sesuai pembagian tugas kelompok:
- **Package 01** (commit `d6158a6`): Input, preprocessing, color conversion.
- **Package 02** (commit `f5f1349`): DWT, DCT, pipeline hybrid.
- **Package 03** (commit `f045866`): QIM embedding dan extraction.
- **Package 04** (commit `5d12581`): Simulasi serangan, evaluasi, experiment runner, report generator.
- **Update & revisi** (commit `ef7e107`): Perubahan Delta, parameter eksperimen, dan penambahan fitur.

---

## 3. Tabel Perbandingan Utama

| No. | Aspek | Konfigurasi Awal | Konfigurasi Terbaru | Jenis Perubahan | Alasan/Tujuan | Bukti Sumber |
|:---:|---|---|---|---|---|---|
| 1 | **Delta QIM (Δ)** | 30.0 | 60.0 | Berubah (nilai naik 2×) | Meningkatkan robustness; Δ=30 diidentifikasi terlalu kecil | `git diff config.py`; komentar `config.py` terbaru; `ALUR_PENELITIAN.md` (menyebut Δ=30); CSV menampilkan `qim_delta=60.0` |
| 2 | **QIM_DELTA ada di config.py** | Tidak ada (config awal belum memiliki field ini) | Ada (`QIM_DELTA = 60.0`) | Ditambahkan | Sentralisasi parameter — sebelumnya di komentar pkg-02 saja | `git diff f5f1349 HEAD -- config.py` |
| 3 | **OUTPUT_VISUAL_DIR** | Tidak ada | Ditambahkan | Ditambahkan | Mendukung penyimpanan hasil visual per tahapan eksperimen | `git diff config.py`; baris `+OUTPUT_VISUAL_DIR = ...` |
| 4 | **WATERMARK_KEEP_ASPECT** | Tidak ada | `True` | Ditambahkan | Mempertahankan aspect ratio logo saat preprocessing | `config.py` terbaru; tidak ada di commit pkg-02 |
| 5 | **Jumlah pengulangan default** | 10 (`n_repeats=10`) | 1 (`DEFAULT_N_REPEATS=1`) | Berubah | Menyederhanakan eksperimen menjadi 54 skenario; seed deterministik mencukupi | `experiment_runner.py` baris 130; README.md `--repeats 1 → 54 skenario`; CSV `repeat=0` semua |
| 6 | **Total skenario eksperimen** | 528 (dengan n_repeats=10) | 54 (dengan n_repeats=1) | Berubah | Efisiensi eksekusi; single-run dengan seed deterministik | `ALUR_PENELITIAN.md` (mencantumkan "528 skenario"); `analysis_summary.md` ("54 skenario") |
| 7 | **Variasi parameter serangan** | Lebih banyak (4 var Gaussian, 4 S&P, 4 JPEG, 3 Median — 15 kondisi) | 2 per jenis serangan (8 kondisi + 1 no attack = 9 per kanal) | Berubah | Fokus pada variasi yang paling representatif | `ALUR_PENELITIAN.md` (menyebut "4×10 Gaussian, 4×10 S&P, 4 JPEG, 3 Median"); `experiment_runner.py` `DEFAULT_ATTACK_GRID` terbaru |
| 8 | **Direktori output utama** | `outputs/` | `outputnew/` (melalui `outputs_v3/`) | Berubah | Isolasi hasil eksperimen versi berbeda; backward compatibility | Pemeriksaan folder; `app.py` referensi `outputnew` |
| 9 | **Implementasi DWT** | Haar, level 1 | Haar, level 1 | **Tetap** | — | `hybrid_dwt_dct.py`; `config.py`; `ALUR_PENELITIAN.md` |
| 10 | **Ukuran blok DCT** | 8×8 | 8×8 | **Tetap** | — | `hybrid_dwt_dct.py` `DEFAULT_BLOCK_SIZE=8` |
| 11 | **Posisi koefisien DCT** | (2, 3) | (2, 3) | **Tetap** | — | `hybrid_dwt_dct.py` `DEFAULT_COEFF_POSITION=(2,3)` |
| 12 | **Ukuran watermark** | 32×32 | 32×32 | **Tetap** | — | `config.py` `WATERMARK_SIZE=(32,32)` |
| 13 | **Kanal warna** | R, G, B, Y, Cb, Cr (6 kanal) | R, G, B, Y, Cb, Cr (6 kanal) | **Tetap** | — | `config.py`; `experiment_runner.py` |
| 14 | **Konversi YCbCr** | ITU-R BT.601 | ITU-R BT.601 | **Tetap** | — | `color_conversion.py` |
| 15 | **Binarisasi watermark** | Otsu thresholding | Otsu thresholding | **Tetap** | — | `preprocessing.py`; `config.py` |
| 16 | **Metrik evaluasi** | PSNR, SSIM, NCC, BER | PSNR, SSIM, NCC, BER | **Tetap** | — | `evaluation.py` |
| 17 | **NCC yang digunakan** | Zero-mean (Pearson) | Zero-mean (Pearson) | **Tetap** | — | `evaluation.py` baris 258–261 |
| 18 | **Strategi pemilihan blok** | Raster order | Raster order | **Tetap** | — | `hybrid_dwt_dct.py` `BLOCK_SELECTION_STRATEGY='raster'` |
| 19 | **Jenis serangan** | Gaussian, S&P, JPEG, Median (4 jenis) | Gaussian, S&P, JPEG, Median (4 jenis) | **Tetap** | — | `experiment_runner.py` `DEFAULT_ATTACK_GRID` |
| 20 | **Blind extraction** | Ya | Ya | **Tetap** | — | `qim_extraction.py`; `hybrid_dwt_dct.py` |

---

## 4. Analisis Detail Setiap Perubahan Penting

### 4.1 Delta QIM (Δ): 30.0 → 60.0

**Kondisi sebelumnya:**  
Delta awal bernilai **30.0**. Bukti:
- File `ALUR_PENELITIAN.md` (versi termodifikasi, masih memuat referensi lama) mencantumkan: *"Quantization step Delta = 30.0"* pada bagian diagram alur (baris 49).
- File `ALUR_PENELITIAN.md` pada bagian hasil eksperimen (baris 190) menyebut: *"Berdasarkan eksekusi 528 skenario pada citra host 4.2.03.png dan watermark logo.png dengan Δ = 30.0"*.
- Fallback constant dalam `qim_embedding.py` dan `qim_extraction.py` adalah `30.0`: `DEFAULT_DELTA: float = 30.0  # fallback jika config tidak tersedia`.
- Contoh penggunaan dalam docstring `qim_embedding.py` masih mencantumkan `delta=30.0` (baris 186, 163).

**Kondisi terbaru:**  
Delta diubah menjadi **60.0**. Bukti:
- `config.py` terbaru: `QIM_DELTA = 60.0` dengan komentar: *"Delta 60.0 dipilih sebagai kompromi kualitas citra (~47 dB) dan robustness (Delta 80.0 lebih tangguh pada noise/filtering, namun PSNR turun ke ~44.7 dB)"*.
- File `outputnew/metrics/experiment_results.csv`: kolom `qim_delta` seluruh baris bernilai `60.0`.
- `git diff f5f1349 HEAD -- config.py` mengkonfirmasi bahwa `QIM_DELTA` ditambahkan sebagai bagian dari update `ef7e107`.

**Perbandingan hasil yang terdokumentasi:**  
- Dengan Δ=30.0 (dari `ALUR_PENELITIAN.md`): PSNR channel 53.21–53.69 dB.
- Dengan Δ=60.0 (dari `outputnew/metrics/summary_no_attack.csv`): PSNR channel 46.34–47.68 dB.
- Penurunan PSNR ~6 dB merupakan dampak langsung dari peningkatan Δ — distorsi per koefisien lebih besar.

**Alasan perubahan (dari komentar `config.py`):**  
*"Nilai lebih besar → watermark lebih robust, kualitas citra lebih rendah. Delta 60.0 dipilih sebagai kompromi kualitas citra (~47 dB) dan robustness."*

> **Catatan:** Komentar tersebut menyebut Δ=80.0 juga pernah dipertimbangkan. Tidak ditemukan bukti eksperimen dengan Δ=80.0 pernah dijalankan dan tersimpan hasilnya. Ini disimpulkan sebagai **evaluasi desain**, bukan eksperimen yang dieksekusi.

**Dampak terhadap penelitian:**  
- PSNR turun ~6 dB (dari ~53 dB ke ~47 dB) — masih dalam rentang baik (> 40 dB).
- Robustness meningkat: watermark lebih tahan terhadap distorsi kecil (noise, JPEG ringan) karena "jarak" antar codebook dua kali lipat lebih besar.

---

### 4.2 Jumlah Pengulangan: n_repeats=10 → 1

**Kondisi sebelumnya:**  
Berdasarkan `ALUR_PENELITIAN.md`: *"528 skenario baris"*, dengan perhitungan: *"6 × (1 + 7 + 8×10) = 528 baris"*. Ini mengindikasikan n_repeats=10 untuk Gaussian dan S&P.

README.md (baris 109): *"Perintah default di atas menjalankan 10 kali repetisi untuk serangan acak (Gaussian dan Salt & Pepper), menghasilkan 528 skenario eksperimen."*

**Kondisi terbaru:**  
`experiment_runner.py` baris 130: `DEFAULT_N_REPEATS = 1`  
README.md baris 120: *"`--repeats <int>`: Jumlah pengulangan serangan acak (default: `1`, menghasilkan 54 skenario)."*  
CSV `outputnew`: kolom `repeat` seluruh baris bernilai `0` (indeks pengulangan pertama).

**Alasan perubahan (berdasarkan konteks yang tersedia):**  
Pengurangan ke n=1 dilakukan untuk menyederhanakan eksperimen menjadi 54 skenario dengan seed deterministik. Hal ini mengurangi waktu eksekusi dan kompleksitas, sambil tetap memungkinkan reproducibility melalui seed yang diturunkan secara deterministik.

> **Analisis teknis:** Dengan seed deterministik (zlib.crc32 + SeedSequence), satu pengulangan sudah menghasilkan hasil yang dapat direproduksi 100%. Namun, untuk mendapatkan estimasi performa yang stabil secara statistik, beberapa pengulangan tetap lebih direkomendasikan (seperti yang terlihat dari perbandingan `outputs_v2` n=5 vs `outputnew` n=1 dalam `analysis_summary.md`).

**Perbandingan hasil yang terdokumentasi (`analysis_summary.md`, Bagian E):**

| Kondisi | Gaussian var=0.001 (NCC) | Gaussian var=0.005 (NCC) |
|---|---|---|
| n=1 (outputnew) | R: 0.8510, G: 0.8316, Cb: 0.8374 | R: 0.2248, G: 0.2094, Cb: 0.2011 |
| n=5 rata-rata (outputs_v2) | R: 0.8513, G: 0.8319, Cb: 0.8599 | R: 0.2290, G: 0.2183, Cb: 0.2140 |
| Selisih | ≤ 0.026 | ≤ 0.013 |

Perbedaan antar n=1 dan rata-rata n=5 kecil untuk Gaussian, namun lebih besar untuk S&P amount=0.03 (hingga 0.078 pada beberapa kanal). Ini wajar — noise density tinggi → variasi antar-seed lebih besar.

---

### 4.3 Variasi Parameter Serangan: Lebih Banyak → Lebih Sedikit

**Kondisi sebelumnya (dari `ALUR_PENELITIAN.md`, baris 60–64):**
```
- Gaussian Noise  : 4 variansi × 10 rep
- Salt & Pepper   : 4 amount × 10 rep
- JPEG Compression: 4 quality factor
- Median Filtering: 3 kernel size
- No Attack       : 1
```
Total per kanal: 1 + 4×10 + 4×10 + 4 + 3 = 88; total: 6×88 = 528

**Kondisi terbaru (dari `experiment_runner.py` `DEFAULT_ATTACK_GRID`):**
```python
AttackSpec("Gaussian Noise", "gaussian", gaussian_noise, "variance", (0.001, 0.005), True),
AttackSpec("Salt and Pepper", "saltpepper", salt_and_pepper, "amount", (0.01, 0.03), True),
AttackSpec("JPEG Compression", "jpeg", jpeg_compression, "quality", (50, 20), False),
AttackSpec("Median Filtering", "median", median_filtering, "kernel_size", (3, 5), False),
```
Masing-masing 2 variasi; total per kanal: 1 + 2 + 2 + 2 + 2 = 9; total: 6×9 = 54.

**Perbandingan variasi parameter serangan secara detail:**

| Jenis Serangan | Variasi Awal | Variasi Terbaru | Status |
|---|---|---|---|
| Gaussian | 4 variasi (tidak diketahui persis nilainya, hanya 528 skenario yang terdokumentasi) | {0.001, 0.005} | Berkurang (4→2) |
| Salt & Pepper | 4 variasi (tidak diketahui persis nilainya) | {0.01, 0.03} | Berkurang (4→2) |
| JPEG | 4 variasi quality factor | {50, 20} | Berkurang (4→2) |
| Median | 3 variasi kernel | {3, 5} | Berkurang (3→2) |
| Jumlah pengulangan | 10 (Gaussian & S&P) | 1 (semua) | Berkurang |

> **Catatan:** Nilai parameter variasi awal (misalnya 4 variasi Gaussian yang digunakan) **tidak ditemukan secara eksplisit** dalam kode atau dokumentasi yang tersedia. `ALUR_PENELITIAN.md` hanya menyebut jumlah variasi, bukan nilainya. Ini ditandai sebagai **informasi yang tidak lengkap** — peneliti perlu memeriksa `outputs/metrics/experiment_results.csv` (eksperimen versi lama) untuk mendapatkan nilai pastinya jika diperlukan.

---

### 4.4 Penambahan `WATERMARK_KEEP_ASPECT = True`

**Kondisi sebelumnya:**  
Field `WATERMARK_KEEP_ASPECT` tidak ada di commit `f5f1349` (Package 02). Implementasi `preprocessing.py` menggunakan `getattr(config, "WATERMARK_KEEP_ASPECT", True)` — fallback ke `True` jika tidak ada.

**Kondisi terbaru:**  
Field ditambahkan secara eksplisit: `WATERMARK_KEEP_ASPECT = True`

**Dampak:** Memastikan logo watermark di-pad ke bujur sangkar dengan nilai 255 sebelum di-resize ke 32×32, sehingga aspect ratio logo dipertahankan. Ini mencegah logo terdistorsi (misalnya logo persegi panjang menjadi kotak).

> **Analisis teknis:** Karena fallback `getattr()` sudah `True`, perilaku aktual sudah sama sejak Package 01. Penambahan ke `config.py` bersifat dokumentasi dan eksplisit saja.

---

### 4.5 Penambahan `OUTPUT_VISUAL_DIR`

**Kondisi sebelumnya:**  
Tidak ada dalam commit `f5f1349`. Hanya ada `OUTPUT_METRICS_DIR` dan `OUTPUT_FIGURES_DIR`.

**Kondisi terbaru:**  
Ditambahkan: `OUTPUT_VISUAL_DIR = OUTPUT_DIR / "visual_results"`

**Dampak:** Mendukung penyimpanan hasil visual per tahapan eksperimen (gambar citra host asli, citra ter-watermark, citra setelah serangan, dan watermark yang diekstraksi) yang digunakan oleh `visual_manager.py` dan HTML viewer.

---

### 4.6 Direktori Output: `outputs/` → `outputnew/`

**Riwayat direktori output:**

| Versi | Folder | Konfigurasi | Keterangan |
|---|---|---|---|
| Versi 1 | `outputs/` | Δ=30, banyak variasi serangan, n_repeats=10 | Eksperimen awal, 528 skenario |
| Versi 2 | `outputs_v2/` | Δ=60, 2 variasi per serangan, n_repeats=5 | Eksperimen menengah |
| Versi 3 | `outputs_v3/` (kemudian diganti nama `outputnew/`) | Δ=60, 2 variasi per serangan, n_repeats=1 | Eksperimen final |

**Konfirmasi:** File `outputnew/metrics/analysis_summary.md` secara eksplisit membandingkan `outputs_v3/` (n=1) dengan `outputs_v2/` (n=5) dan mengkonfirmasi bahwa kedua direktori tersebut berbeda konfigurasi.

---

## 5. Tabel Variasi Parameter Serangan — Detail

| Jenis Serangan | Parameter | Variasi Awal | Variasi Terbaru | Status | Bukti |
|---|---|---|---|---|---|
| Gaussian Noise | `variance` | Tidak diketahui persis (4 variasi — nilai tidak terdokumentasi) | {0.001, 0.005} | Berkurang | `ALUR_PENELITIAN.md` (jumlah); `experiment_runner.py` (nilai terbaru) |
| Salt & Pepper | `amount` | Tidak diketahui persis (4 variasi) | {0.01, 0.03} | Berkurang | `ALUR_PENELITIAN.md` (jumlah); `experiment_runner.py` (nilai terbaru) |
| JPEG Compression | `quality` | 4 quality factor (mungkin {90, 70, 50, 30} berdasarkan tabel `ALUR_PENELITIAN.md` Bagian B) | {50, 20} | Berkurang dan nilai diubah | `ALUR_PENELITIAN.md` tabel JPEG (Q90, Q70, Q50, Q30); `experiment_runner.py` |
| Median Filtering | `kernel_size` | 3 kernel size (mungkin {3, 5, 7}) | {3, 5} | Berkurang | `ALUR_PENELITIAN.md` (3 kernel size); `experiment_runner.py` |
| Gaussian repeats | `n_repeats` | 10 | 1 | Berkurang | `ALUR_PENELITIAN.md`; `experiment_runner.py` |
| S&P repeats | `n_repeats` | 10 | 1 | Berkurang | `ALUR_PENELITIAN.md`; `experiment_runner.py` |
| JPEG repeats | `n_repeats` | 1 (deterministik) | 1 (deterministik) | Tetap | Konsisten di semua versi |
| Median repeats | `n_repeats` | 1 (deterministik) | 1 (deterministik) | Tetap | Konsisten di semua versi |

> **Catatan khusus JPEG:** Tabel pada `ALUR_PENELITIAN.md` (Bagian B, baris 200–207) menampilkan hasil JPEG pada Quality {90, 70, 50, 30}. Ini mengkonfirmasi bahwa konfigurasi awal menggunakan 4 quality factor tersebut. Konfigurasi terbaru memilih Quality {50, 20} — lebih agresif, berfokus pada pengujian ketahanan pada kompresi sedang hingga berat.

---

## 6. Bagian yang Tetap Sama

| Aspek | Nilai | Status | Bukti |
|---|---|---|---|
| Wavelet | Haar | Tetap | Semua versi kode; `ALUR_PENELITIAN.md` |
| Level DWT | 1 | Tetap | `config.py`; `hybrid_dwt_dct.py` |
| Boundary mode DWT | periodization | Tetap | `hybrid_dwt_dct.py` |
| Ukuran blok DCT | 8×8 | Tetap | `config.py`; `hybrid_dwt_dct.py` |
| Posisi koefisien DCT | (2, 3) | Tetap | `hybrid_dwt_dct.py` `DEFAULT_COEFF_POSITION` |
| Ukuran watermark biner | 32×32 | Tetap | `config.py`; semua versi |
| Metode binarisasi | Otsu | Tetap | `config.py`; `preprocessing.py` |
| Interpolasi resize | INTER_AREA | Tetap | `config.py` |
| Konversi YCbCr | ITU-R BT.601 | Tetap | `color_conversion.py` |
| Ruang warna | R, G, B, Y, Cb, Cr | Tetap | `config.py`; semua versi |
| Jenis serangan (4 jenis) | Gaussian, S&P, JPEG, Median | Tetap | `attack_simulation.py` semua versi |
| Metrik evaluasi (4 metrik) | PSNR, SSIM, NCC, BER | Tetap | `evaluation.py` |
| Rumus NCC (zero-mean Pearson) | Pearson correlation | Tetap | `evaluation.py` |
| Rumus BER | Error rate biner | Tetap | `evaluation.py` |
| Blind extraction | Ya (tidak butuh host asli) | Tetap | `qim_extraction.py`; `hybrid_dwt_dct.py` |
| Embedding pada subband LL | LL Haar level 1 | Tetap | `hybrid_dwt_dct.py` |
| Pemilihan blok (raster order) | Raster | Tetap | `hybrid_dwt_dct.py` |
| Data range untuk PSNR/SSIM | 255 (konstan) | Tetap | `evaluation.py` `DATA_RANGE = 255.0` |
| Objek pembanding PSNR/SSIM channel | Channel asli vs. channel watermarked float64 | Tetap | `evaluation.py`; `experiment_runner.py` |
| Seed base | 42 | Tetap | `experiment_runner.py` `DEFAULT_BASE_SEED = 42` |
| Metode derive_seed | zlib.crc32 + SeedSequence | Tetap | `experiment_runner.py` |
| Seed = sama untuk semua kanal | Ya | Tetap | `experiment_runner.py` `derive_seed()` |

---

## 7. Ringkasan Status Perubahan

| Aspek | Status | Ringkasan |
|---|---|---|
| **Delta QIM (Δ)** | Berubah | 30.0 → 60.0; terverifikasi dari git diff dan CSV hasil eksperimen; PSNR turun ~6 dB, robustness meningkat |
| **Metode DWT-DCT** | Tetap | Haar level 1; DCT 8×8; LL subband; identik di semua versi |
| **Posisi koefisien DCT** | Tetap | (2, 3) sejak Package 02 |
| **Preprocessing** | Sebagian berubah | `WATERMARK_KEEP_ASPECT` ditambahkan ke config; perilaku aktual sudah sama sejak awal (fallback True) |
| **Ruang warna** | Tetap | 6 kanal (R, G, B, Y, Cb, Cr) sejak Package 01 |
| **Jenis serangan** | Tetap | 4 jenis (Gaussian, S&P, JPEG, Median) sejak Package 04 |
| **Variasi parameter serangan** | Berubah | Berkurang dari 4 variasi → 2 variasi per jenis; nilai parameter JPEG dan Median juga diubah |
| **Jumlah pengulangan** | Berubah | 10 → 1; menyebabkan perubahan total skenario 528 → 54 |
| **Jumlah skenario total** | Berubah | 528 → 54; terverifikasi dari CSV (55 baris = 1 header + 54 data) |
| **Metrik evaluasi** | Tetap | PSNR, SSIM, NCC (Pearson), BER; rumus identik |
| **Objek pembanding metrik** | Tetap | Konvensi pembanding (channel asli vs. watermarked, watermark asli vs. extracted) tetap sama |
| **Pipeline eksperimen** | Sebagian berubah | Urutan dan logika inti tetap; `OUTPUT_VISUAL_DIR` ditambahkan; direktori output berubah |
| **Direktori output** | Berubah | `outputs/` → `outputs_v2/` → `outputs_v3/` → `outputnew/`; isolasi per versi |

---

## 8. Implikasi terhadap Penulisan Paper

### 8.1 Perubahan yang Menjadi Bagian Metodologi Final

Bagian-bagian berikut harus dijelaskan dalam paper sebagai metodologi yang digunakan:

| Perubahan | Bagian Paper |
|---|---|
| **Δ = 60.0** (bukan 30.0) | Bagian Metodologi — Parameter Embedding |
| **2 variasi per serangan** (bukan 4) | Bagian Metodologi — Skenario Eksperimen |
| **n=1 dengan seed deterministik** | Bagian Metodologi — Desain Eksperimen |
| **54 skenario** (bukan 528) | Bagian Metodologi — Jumlah Eksperimen |

### 8.2 Perubahan sebagai Penyempurnaan Eksperimen

Perubahan berikut relevan untuk disebutkan sebagai justifikasi desain eksperimen, namun tidak harus menjadi isi utama paper:

| Perubahan | Relevansi |
|---|---|
| Pengurangan variasi dari 4 ke 2 | Pemilihan variasi yang paling representatif untuk penelitian komparatif |
| Perubahan nilai JPEG quality (90/70/50/30 → 50/20) | Fokus pada pengujian ketahanan pada kompresi sedang dan berat |
| Pengurangan kernel Median (3/5/7 → 3/5) | Kernel 7×7 sangat destruktif, pengujian kernel 3 dan 5 sudah cukup representatif |

### 8.3 Perubahan Teknis yang Hanya Berkaitan dengan Implementasi Program

Tidak perlu disebutkan dalam paper kecuali pada bagian implementasi teknis:

- Penambahan `OUTPUT_VISUAL_DIR` ke `config.py`.
- Penggantian nama folder `outputs_v3/` → `outputnew/`.
- Penambahan field `WATERMARK_KEEP_ASPECT` secara eksplisit (perilaku tidak berubah).

### 8.4 Perubahan yang Relevan untuk Pembahasan atau Keterbatasan Penelitian

| Aspek | Letak dalam Paper |
|---|---|
| **n=1 untuk serangan stokastik** | Bagian Keterbatasan — efek tidak bisa dibedakan dari variasi sampling |
| **JPEG per kanal grayscale** (bukan RGB) | Bagian Keterbatasan atau Pembahasan — interpretasi keunggulan Cb/Cr terhadap JPEG |
| **Hanya satu citra host** | Bagian Keterbatasan — tidak dapat digeneralisasi |
| **Tidak ada uji signifikansi statistik** | Bagian Pembahasan — selisih kecil antar-kanal tidak disimpulkan sebagai perbedaan bermakna |
| **Perbedaan hasil n=1 vs. n=5** | Bagian Keterbatasan atau Catatan Eksperimen |

### 8.5 Catatan Khusus tentang Referensi Nilai Lama dalam Dokumentasi

File `ALUR_PENELITIAN.md` masih mengandung referensi ke konfigurasi lama (Δ=30, 528 skenario, 4 variasi serangan). Ini karena file tersebut merupakan dokumentasi perjalanan penelitian yang dimodifikasi. Peneliti perlu **memperbarui `ALUR_PENELITIAN.md`** agar konsisten dengan konfigurasi final jika digunakan sebagai dokumen resmi.

---

## 9. Kesimpulan Perjalanan Pengembangan

### Kronologi Berdasarkan Git Commits

Berdasarkan git log yang terverifikasi:

1. **Fase Pembangunan (Package 01–03):** Implementasi modul inti — preprocessing, konversi warna, DWT, DCT, QIM. Pada fase ini, Δ belum ada di `config.py` (ditambahkan kemudian). DWT, DCT, dan parameter inti sudah ditetapkan sejak Package 02.

2. **Fase Eksperimen Awal (Package 04 + outputs/):** Eksperimen dijalankan dengan Δ=30.0, 4 variasi serangan, n_repeats=10 → 528 skenario. Ini menghasilkan data di folder `outputs/`.

3. **Fase Revisi Parameter (outputs_v2/):** Δ dinaikkan ke 60.0. n_repeats diturunkan ke 5. 2 variasi per serangan. Menghasilkan data di `outputs_v2/`.

4. **Fase Final (outputs_v3/ → outputnew/):** n_repeats ditetapkan ke 1 dengan seed deterministik. 2 variasi per serangan. Menghasilkan 54 skenario. Direktori diganti nama dari `outputs_v3/` ke `outputnew/`.

> **Catatan:** Urutan fase "awal → v2 → v3" disimpulkan dari konten dokumentasi (`ALUR_PENELITIAN.md` mereferensi 528 skenario dan Δ=30), perbandingan dalam `analysis_summary.md` (menyebut `outputs_v2/` n=5), dan struktur folder yang ada. Tanggal pasti setiap fase tidak tersedia dari git log yang diperoleh.

### Kesimpulan Utama

- **Delta QIM adalah perubahan paling signifikan** — mengubah karakteristik embedding secara fundamental (PSNR turun ~6 dB, robustness meningkat).
- **Jumlah skenario berkurang dari 528 ke 54** — bukan karena pengurangan fitur, melainkan keputusan desain untuk menyederhanakan eksperimen sambil tetap mencakup semua kombinasi kanal dan jenis serangan.
- **Semua aspek algoritma inti tidak berubah** — DWT Haar level 1, DCT 8×8 posisi (2,3), rumus QIM, pipeline hybrid, blind extraction, 6 kanal warna, 4 jenis serangan, 4 metrik evaluasi.
- **Konfigurasi final yang digunakan untuk paper adalah `outputnew/`** — Δ=60.0, n=1, 2 variasi per serangan, 54 skenario total.
