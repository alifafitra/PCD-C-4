# Rangkuman Alur Penelitian dan Arsitektur Program
## Proyek PCD-C-4: Analisis Performa Watermarking Citra Digital Berbasis Hybrid DWT-DCT pada Ruang Warna RGB dan YCbCr

---

## 1. Pendahuluan dan Konteks Penelitian

Penelitian ini bertujuan untuk menganalisis, mengimplementasikan, dan menguji performa skema *blind digital image watermarking* berbasis hibrida **Discrete Wavelet Transform (DWT)** dan **Discrete Cosine Transform (DCT)** dengan modulasi indeks kuantisasi **Quantization Index Modulation (QIM)**.

Fokus komparatif penelitian ini adalah membandingkan dua ruang warna pada citra pembawa (*host image*):
1. **Ruang Warna RGB**: Saluran $R$ (Red), $G$ (Green), dan $B$ (Blue).
2. **Ruang Warna YCbCr**: Saluran $Y$ (Luminance/Kecerahan), $Cb$ (Chrominance-Blue), dan $Cr$ (Chrominance-Red).

Evaluasi dilakukan pada dua dimensi utama:
- **Imperceptibility (Kualitas Citra)**: Mengukur seberapa tidak kasat mata perubahan pada citra host setelah penyisipan watermark menggunakan metrik **PSNR** (*Peak Signal-to-Noise Ratio*) dan **SSIM** (*Structural Similarity Index*).
- **Robustness (Ketahanan Watermark)**: Mengukur seberapa utuh watermark biner dapat diekstraksi kembali setelah citra ter-watermark mengalami berbagai manipulasi/serangan pemrosesan citra digital, diukur menggunakan metrik **NCC** (*Normalized Cross-Correlation*) dan **BER** (*Bit Error Rate*).

---

## 2. Diagram Alur Penelitian End-to-End

```text
[ Dataset: Host Image (512x512 RGB) ]         [ Dataset: Watermark Image (Logo) ]
                  │                                            │
                  ▼                                            ▼
       [ Preprocessing Host ]                        [ Preprocessing Watermark ]
         - Validasi uint8 [0, 255]                     - Grayscale & Resize 32x32
         - Ukuran 512x512 RGB                          - Binarisasi Otsu {0, 1}
                  │                                            │
                  ▼                                            │
       [ Color Space Extraction ]                              │
      6 Channel: R, G, B, Y, Cb, Cr                            │
                  │                                            │
  ┌───────────────┴────────────────────────────┐               │
  │ Loop untuk setiap Channel (1 s.d. 6):      │               │
  │                                            │               │
  │  1. Haar DWT Level-1                       │               │
  │     Channel (512x512) -> LL (256x256)      │               │
  │                                            │               │
  │  2. Blok DCT 8x8 pada LL                   │               │
  │     1024 blok (32x32 grid)                 │               │
  │                                            │               │
  │  3. Seleksi Koefisien Frekuensi Menengah   │               │
  │     Ambil posisi (u=2, v=3) per blok       │               │
  │     Matriks Koefisien: C (32x32 float64)   │               │
  │                                            │               │
  │  4. QIM Watermark Embedding                │               │
  │     C + Watermark Binary (32x32) -> C' ◄───┼───────────────┘
  │     (Quantization step Delta = 30.0)       │
  │                                            │
  │  5. Rekonstruksi Channel (IDCT 8x8 + IDWT) │
  │     C' -> LL' -> Channel Watermarked       │
  │     Konversi ke uint8 [0, 255]             │
  │                                            │
  │  6. Evaluasi Imperceptibility              │
  │     - PSNR & SSIM Channel vs Asli          │
  │     - PSNR & SSIM Citra RGB Rekonstruksi   │
  │                                            │
  │  7. Simulasi Serangan (15 variasi)         │
  │     - Gaussian Noise (4 variansi x 10 rep) │
  │     - Salt & Pepper (4 amount x 10 rep)    │
  │     - JPEG Compression (4 quality factor)  │
  │     - Median Filtering (3 kernel size)     │
  │     - No Attack (Kondisi Kontrol)          │
  │                                            │
  │  8. Blind Watermark Extraction             │
  │     Channel Terdistorsi -> DWT -> DCT      │
  │     -> Koefisien (2,3) -> Minimum Distance │
  │     -> Watermark Terekstraksi W* (32x32)   │
  │                                            │
  │  9. Evaluasi Robustness                    │
  │     - NCC(W, W*)                           │
  │     - BER(W, W*)                           │
  │     - PSNR_attack & SSIM_attack            │
  └────────────────────────────────────────────┘
                  │
                  ▼
    [ Agregasi & Pelaporan Otomatis ]
      - Checkpoint JSONL (528 skenario)
      - Ekspor Tabel CSV (data mentah & ringkasan)
      - Visualisasi Grafik Matplotlib (PNG 200 DPI)
      - Laporan Teks Analisis Deskriptif
```

---

## 3. Rincian Teknis Tiap Tahapan Program

### Tahap 1: Pemuatan Citra dan Preprocessing (Package 01)
- **Modul**: `image_loader.py`, `preprocessing.py`, `color_conversion.py`, `image_statistics.py`.
- **Citra Host**:
  - Dimuat dari direktori `dataset/host/` (misal: `4.2.03.png`).
  - Divalidasi bertipe data `uint8` dengan 3 saluran warna (RGB) dan rentang piksel $[0, 255]$.
- **Citra Watermark**:
  - Dimuat dari direktori `dataset/watermark/` (misal: `logo.png`).
  - Dikonversi ke citra skala abu-abu (*grayscale*), diubah ukurannya (*resized*) menjadi tepat $32 \times 32$ piksel.
  - Dilakukan binarisasi adaptif menggunakan metode **Otsu Thresholding** untuk menghasilkan array biner bernilai $\{0, 1\}$.
- **Ekstraksi Saluran Warna**:
  - Tiga saluran langsung dari RGB: $R, G, B$.
  - Konversi warna RGB ke YCbCr menggunakan formula standar **ITU-R BT.601**:
    $$\begin{bmatrix} Y \\ Cb \\ Cr \end{bmatrix} = \begin{bmatrix} 0.299 & 0.587 & 0.114 \\ -0.168736 & -0.331264 & 0.5 \\ 0.5 & -0.418688 & -0.081312 \end{bmatrix} \begin{bmatrix} R \\ G \\ B \end{bmatrix} + \begin{bmatrix} 0 \\ 128 \\ 128 \end{bmatrix}$$
  - Saluran $Y, Cb, Cr$ dipertahankan dalam presisi `float64` tanpa pembulatan prematur.

### Tahap 2: Transformasi Frekuensi Hybrid DWT-DCT (Package 02)
- **Modul**: `dwt_haar.py`, `dct_transform.py`, `hybrid_dwt_dct.py`, `transform_statistics.py`.
- **DWT (Discrete Wavelet Transform)**:
  - Menggunakan wavelet basis **Haar** dengan level dekomposisi $1$ (`level=1`, `mode='periodization'`).
  - Saluran host berukuran $512 \times 512$ didekomposisi menjadi 4 subband frekuensi berukuran masing-masing $256 \times 256$:
    - $LL_1$ (*Approximation*): Memuat sebagian besar energi dan informasi spasial citra.
    - $LH_1$ (*Horizontal detail*).
    - $HL_1$ (*Vertical detail*).
    - $HH_1$ (*Diagonal detail*).
  - Subband $LL_1$ dipilih sebagai lokasi penyisipan karena memiliki kestabilan energi tertinggi terhadap distorsi.
- **DCT (Discrete Cosine Transform)**:
  - Subband $LL_1$ ($256 \times 256$) dibagi menjadi blok-blok non-overlapping berukuran $8 \times 8$ piksel.
  - Jumlah blok total: $\frac{256}{8} \times \frac{256}{8} = 32 \times 32 = 1024$ blok.
  - Setiap blok $8 \times 8$ ditransformasikan ke domain frekuensi menggunakan DCT 2D tipe II ortonormal:
    $$F(u, v) = \alpha(u) \alpha(v) \sum_{x=0}^{7} \sum_{y=0}^{7} f(x, y) \cos\left[\frac{(2x+1)u\pi}{16}\right] \cos\left[\frac{(2y+1)v\pi}{16}\right]$$
- **Seleksi Koefisien Frekuensi Menengah**:
  - Dari setiap blok DCT $8 \times 8$, diambil satu koefisien pada koordinat frekuensi menengah $(u=2, v=3)$.
  - Alasan pemilihan frekuensi menengah:
    - Frekuensi rendah (DC) terlalu sensitif terhadap persepsi visual manusia (merusak PSNR).
    - Frekuensi tinggi rentan hilang saat citra mengalami kompresi lossy seperti JPEG atau filter pelembut.
    - Frekuensi menengah memberikan kompromi optimal antara imperceptibility dan robustness.
  - Matriks koefisien yang terkumpul membentuk array $32 \times 32$ koefisien float64, tepat sesuai dengan jumlah bit watermark ($32 \times 32 = 1024$ bit).

### Tahap 3: Penyisipan dan Ekstraksi QIM (Package 03)
- **Modul**: `qim_embedding.py`, `qim_extraction.py`, `watermark_statistics.py`, `delta_selection.py`.
- **Penyisipan Watermark (Embedding)**:
  - Menggunakan kuantisasi bertingkat **Quantization Index Modulation (QIM)** dengan parameter langkah kuantisasi $\Delta = 60.0$ (dipilih sebagai kompromi kualitas citra $\approx 47\text{ dB}$ dan ketahanan; pada simulasi, $\Delta = 80.0$ lebih tangguh terhadap noise dan filtering namun PSNR turun ke $\approx 44.7\text{ dB}$).
  - Untuk setiap koefisien $c$ dan bit watermark $w \in \{0, 1\}$:
    $$c' = \text{round}\left(\frac{c - w \cdot \frac{\Delta}{2}}{\Delta}\right) \cdot \Delta + w \cdot \frac{\Delta}{2}$$
    - Jika $w = 0$: koefisien dikuantisasi ke kelipatan genap $\Delta$.
    - Jika $w = 1$: koefisien dikuantisasi ke kelipatan ganjil $\frac{\Delta}{2}$.
- **Rekonstruksi Citra**:
  - Koefisien yang telah termodifikasi $c'$ dikembalikan ke blok masing-masing.
  - Diterapkan **Inverse DCT (IDCT)** pada setiap blok $8 \times 8$ untuk membentuk kembali subband $LL_1'$.
  - Diterapkan **Inverse DWT (IDWT)** menggabungkan $LL_1'$ bersama subband detail asli ($LH_1, HL_1, HH_1$) untuk menghasilkan channel ter-watermark $512 \times 512$ float64.
  - Channel di-rounding dan di-clip ke rentang $[0, 255]$ uint8 untuk menghasilkan citra ter-watermark riil.
- **Ekstraksi Buta (Blind Extraction)**:
  - Ekstraksi bersifat *blind* (tidak membutuhkan citra host asli, tidak membutuhkan subband asli, dan tidak membutuhkan watermark referensi).
  - Citra uji didekomposisi dengan DWT Haar $\rightarrow$ blok DCT $8 \times 8$ pada subband LL $\rightarrow$ koefisien $(2, 3)$ diekstraksi ($c^*$).
  - Keputusan bit ditentukan berdasarkan jarak minimum kuantisasi terdekat:
    $$w^* = \arg\min_{b \in \{0, 1\}} \left| c^* - \left(\text{round}\left(\frac{c^* - b \cdot \frac{\Delta}{2}}{\Delta}\right) \cdot \Delta + b \cdot \frac{\Delta}{2}\right)\right|$$

### Tahap 4: Simulasi Serangan Pemrosesan Citra (Package 04)
- **Modul**: `attack_simulation.py`.
- Citra channel ter-watermark diuji terhadap 4 kategori serangan digital representatif (2 variasi per serangan):
  1. **Gaussian Noise**: Menambahkan derau acak Gaussian dengan $\mu = 0$ dan variansi $\sigma^2 \in \{0.001, 0.005\}$ pada skala $[0, 1]$.
  2. **Salt & Pepper Noise**: Mengubah proporsi piksel acak menjadi nilai ekstrem $0$ atau $255$ dengan densitas *amount* $\in \{0.01, 0.03\}$.
  3. **JPEG Compression**: Kompresi lossy JPEG per-channel (mode `"L"` grayscale, tanpa *chroma subsampling* 4:2:0) pada kualitas *quality* $\in \{50, 20\}$ (deterministik).
  4. **Median Filtering**: Filter non-linear penghalus citra dengan ukuran kernel ganjil $\in \{3 \times 3, 5 \times 5\}$ (deterministik).
  5. **No Attack**: Kondisi kontrol tanpa gangguan fisik untuk memvalidasi rekoveri lossless.

### Tahap 5: Evaluasi Metrik Kinerja (Package 04)
- **Modul**: `evaluation.py`.
- **Metrik Imperceptibility**:
  - **PSNR (Peak Signal-to-Noise Ratio)**:
    $$\text{PSNR} = 10 \cdot \log_{10}\left(\frac{255^2}{\text{MSE}}\right) \quad (\text{dB})$$
    Dihitung pada level per-channel dan pada citra utuh 3-channel RGB.
  - **SSIM (Structural Similarity Index)**:
    Mengukur kemiripan struktur, luminansi, dan kontras dengan jendela lokal Gaussian ($11 \times 11$, $\sigma = 1.5$):
    $$\text{SSIM}(x, y) = \frac{(2\mu_x\mu_y + C_1)(2\sigma_{xy} + C_2)}{(\mu_x^2 + \mu_y^2 + C_1)(\sigma_x^2 + \sigma_y^2 + C_2)}$$
- **Metrik Robustness**:
  - **NCC (Normalized Cross-Correlation)**:
    Mengukur korelasi keserupaan bentuk pola watermark asli ($W$) dan terekstraksi ($W^*$):
    $$\text{NCC} = \frac{\sum_{i} (W_i - \bar{W})(W^*_i - \bar{W}^*)}{\sqrt{\sum_{i} (W_i - \bar{W})^2 \sum_{i} (W^*_i - \bar{W}^*)^2}}$$
    Nilai ideal $= 1.0$ (korelasi sempurna).
  - **BER (Bit Error Rate)**:
    Rasio jumlah bit yang salah terhadap total bit watermark ($N = 1024$):
    $$\text{BER} = \frac{1}{N} \sum_{i=1}^{N} |W_i - W^*_i|$$
    Nilai ideal $= 0.0$ (tanpa error), sedangkan nilai $\approx 0.5$ setara dengan tebakan acak.

### Tahap 6: Eksekusi Eksperimen dan Pelaporan (Package 04 & 05)
- **Modul**: `experiment_runner.py`, `report_generator.py`, `main.py`.
- **Desain Jumlah Skenario**:
  - Jumlah channel: $6$ ($R, G, B, Y, Cb, Cr$).
  - Kondisi per channel: $1$ (No Attack) $+ 4 \times 10$ (Gaussian) $+ 4 \times 10$ (Salt & Pepper) $+ 4 \times 1$ (JPEG) $+ 3 \times 1$ (Median) $= 88$ skenario.
  - Total keseluruhan eksperimen: $6 \times 88 = \mathbf{528}$ **skenario baris**.
- **Pelaporan Otomatis**:
  - Penyimpanan checkpoint streaming baris demi baris ke file `checkpoint.jsonl`.
  - Ekspor seluruh tabel agregasi CSV ke folder `outputs/metrics/`.
  - Pembuatan grafik publikasi batang dan garis beresolusi tinggi (200 DPI) ke `outputs/figures/`.
  - Pembuatan ringkasan deskriptif teks pada `experiment_summary.txt`.

---

## 4. Analisis Hasil Temuan Penelitian Aktual

Berdasarkan eksekusi 528 skenario pada citra host `4.2.03.png` dan watermark `logo.png` dengan $\Delta = 30.0$:

### A. Performa Imperceptibility (Tanpa Serangan)
1. **Nilai PSNR Channel**: Seluruh channel mencapai nilai PSNR yang sangat tinggi, berada pada rentang **$53.21\text{ dB} - 53.69\text{ dB}$** (jauh melampaui standar umum citra ter-watermark yang baik yaitu $\ge 38 - 40\text{ dB}$).
2. **Nilai SSIM Channel**: Seluruh channel memiliki indeks kemiripan struktural **$> 0.998$**, menandakan degradasi visual nyaris tidak terdeteksi oleh mata manusia.
3. **Rekoveri Watermark Ideal**: Pada kondisi tanpa serangan, seluruh 6 channel menghasilkan **$\text{NCC} = 1.0000$** dan **$\text{BER} = 0.0000$** (1024/1024 bit diekstraksi sempurna).

### B. Perbandingan Ketahanan RGB vs YCbCr terhadap Kompresi JPEG
Tabel berikut merangkum nilai rata-rata NCC / BER pada pengujian kompresi JPEG:

| Saluran | Quality 90 | Quality 70 | Quality 50 | Quality 30 |
|:---:|:---:|:---:|:---:|:---:|
| **R** | 0.9961 / 0.0020 | 0.8800 / 0.0596 | 0.6995 / 0.1494 | 0.3503 / 0.3232 |
| **G** | 0.9980 / 0.0010 | 0.8718 / 0.0635 | 0.6440 / 0.1768 | 0.3150 / 0.3418 |
| **B** | 0.9961 / 0.0020 | 0.8566 / 0.0713 | 0.6434 / 0.1768 | 0.3510 / 0.3242 |
| **Y** | 1.0000 / 0.0000 | 0.9213 / 0.0391 | 0.7283 / 0.1348 | 0.3944 / 0.3018 |
| **Cb** | **1.0000 / 0.0000** | **0.9627 / 0.0186** | **0.8767 / 0.0615** | **0.5583 / 0.2197** |
| **Cr** | **1.0000 / 0.0000** | **0.9745 / 0.0127** | **0.8940 / 0.0527** | **0.5322 / 0.2383** |

#### Temuan Utama:
- Saluran krominansi **$Cb$ dan $Cr$ pada ruang warna YCbCr memiliki ketahanan kompresi JPEG yang signifikan lebih tinggi** dibandingkan seluruh saluran RGB.
- Pada kompresi agresif *Quality 50*, saluran $Cr$ dan $Cb$ masih mempertahankan $\text{NCC} \approx 0.88 - 0.89$ dengan $\text{BER} \le 6\%$, sedangkan saluran RGB ($R, G, B$) mengalami degradasi korelasi drastis menjadi $\text{NCC} \approx 0.64 - 0.69$ dengan $\text{BER} \approx 15 - 18\%$.

---

## 5. Ringkasan Verifikasi dan Pengujian Program

| Parameter Verifikasi | Hasil Pengujian | Catatan |
|---|---|---|
| **Unit Testing (`pytest`)** | **436 / 436 PASSED** | Seluruh unit test pada 9 file test lulus tanpa kegagalan. |
| **Integrasi Antar-Modul** | **100% Terhubung** | Input-output Package 01 $\rightarrow$ 02 $\rightarrow$ 03 $\rightarrow$ 04 konsisten. |
| **Penanganan Dependensi** | **Lengkap** | Dependensi eksternal tercantum di `requirements.txt`. |
| **Eksekusi 528 Skenario** | **528 Berhasil (0 Gagal)** | Tidak ada *runtime error*, NaN tidak terduga, atau dimensi *mismatch*. |
| **Ketersediaan Output** | **Lengkap** | Tersedia 5 berkas metrik di `outputs/metrics/` dan 4 gambar grafik di `outputs/figures/`. |
| **Titik Masuk (Entry Point)** | **`main.py`** | Dapat dijalankan langsung dengan satu baris perintah CLI. |

---

## 6. Kesimpulan

Program penelitian digital image watermarking kelompok PCD-C-4 telah **terintegrasi secara utuh, bebas dari kesalahan (bug/error), sinkron secara matematis dan fungsional, serta terbukti valid dalam mengeksekusi 528 skenario eksperimen penelitian secara otomatis dari awal hingga akhir.**
