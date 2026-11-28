# Analisis Perbandingan Kanal Ruang Warna RGB dan YCbCr pada Watermarking Hybrid DWT-DCT-QIM

**Sumber Data:** `outputs_v3/metrics/` (`experiment_results.csv`, `summary_no_attack.csv`, `summary_with_attack.csv`, `summary_by_attack.csv`)  
**Citra Uji:** Host `4.2.03.png` (512×512 RGB) | Watermark `logo.png` (biner 32×32)  
**Konfigurasi:** DWT Haar level 1, DCT 8×8 koefisien (2,3), QIM Δ = 60.0, single-run (`n_repeats = 1`, seed = 42)

---

## 1. Tujuan Perbandingan

Analisis ini bertujuan untuk mengevaluasi dan membandingkan kinerja enam kanal warna — **R, G, B** pada ruang warna **RGB** serta **Y, Cb, Cr** pada ruang warna **YCbCr** — dalam skema watermarking *Hybrid DWT-DCT-QIM*. Perbandingan dilakukan pada tiga tingkat:
1. **Tingkat 1 (Internal RGB):** Membandingkan kanal R, G, dan B.
2. **Tingkat 2 (Internal YCbCr):** Membandingkan kanal Y, Cb, dan Cr.
3. **Tingkat 3 (RGB vs YCbCr):** Membandingkan keenam kanal untuk mengidentifikasi kanal terbaik dari aspek kualitas citra (*imperceptibility*), ketahanan ekstraksi (*robustness*), serta keseimbangan (*trade-off*) keduanya.

---

## 2. Metode Perhitungan dan Agregasi

1. **Evaluasi *Imperceptibility* (No Attack):**
   - `PSNR_channel` dan `SSIM_channel` dihitung antara kanal host asli dan kanal yang telah disisipi watermark (`data_range = 255.0`).
   - `PSNR_rgb` dan `SSIM_rgb` dicatat sebagai metrik tambahan pada citra RGB utuh. Namun, perbandingan antar-kanal menggunakan `PSNR_channel` dan `SSIM_channel` agar adil, karena `PSNR_rgb` pada penyisipan kanal RGB tampak lebih tinggi akibat MSE terbagi rata ke tiga kanal.
2. **Evaluasi *Robustness* (With Attack):**
   - `NCC` (Pearson zero-mean) dan `BER` dihitung antara watermark biner 32×32 hasil preprocessing dan watermark hasil ekstraksi setelah serangan.
   - `PSNR_attack` dan `SSIM_attack` dihitung dengan mereferensikan **citra host asli** terhadap citra terserang (mengukur total distorsi akibat embedding dan serangan).
3. **Metode Agregasi Ketahanan Keseluruhan:**
   - Hanya skenario `With Attack` yang dimasukkan ke dalam rata-rata ketahanan serangan (kondisi `No Attack` dipisahkan agar tidak menaikkan rata-rata secara artifisial).
   - Terdapat **8 kombinasi serangan dan parameter** (4 jenis serangan × 2 variasi parameter): Gaussian (0.001, 0.005), Salt & Pepper (0.01, 0.03), JPEG Compression (50, 20), dan Median Filtering (3×3, 5×5).
   - Setiap kombinasi serangan–parameter memiliki **bobot yang sama** (1/8) dalam perhitungan rata-rata keseluruhan per kanal. Setiap kombinasi dijalankan tepat satu kali (`n = 1`).

---

## 3. Hasil No Attack (Imperceptibility & Ekstraksi Tanpa Serangan)

| Ruang Warna | Kanal | PSNR Kanal (dB) | SSIM Kanal | PSNR RGB (dB)* | SSIM RGB* | NCC | BER |
|---|---|---|---|---|---|---|---|
| RGB | R | 47.56 | 0.9972 | 52.03 | 0.9990 | 1.0000 | 0.0000 |
| RGB | G | 47.61 | **0.9979** | 52.13 | 0.9993 | 1.0000 | 0.0000 |
| RGB | B | 47.57 | 0.9978 | 52.02 | 0.9992 | 1.0000 | 0.0000 |
| YCbCr | Y | **47.68** | 0.9976 | 47.36 | 0.9976 | 1.0000 | 0.0000 |
| YCbCr | Cb | 46.68 | 0.9924 | 46.26 | 0.9975 | 1.0000 | 0.0000 |
| YCbCr | Cr | 46.34 | 0.9906 | 46.97 | 0.9972 | 1.0000 | 0.0000 |

*\*Metrik RGB utuh bersifat tambahan; perbandingan antar-kanal didasarkan pada PSNR/SSIM Kanal.*

**Analisis No Attack:**
- **Kualitas Citra:** Seluruh enam kanal menghasilkan kualitas visual yang sangat baik (`PSNR_channel > 46 dB` dan `SSIM_channel > 0.99`). Kanal **Y** mencatat PSNR tertinggi (`47.68 dB`), sedangkan kanal **G** mencatat SSIM tertinggi (`0.9979`). Kanal krominans **Cb** (`46.68 dB`) dan **Cr** (`46.34 dB`) memiliki PSNR sedikit lebih rendah, dengan selisih maksimum antar-kanal sebesar `1.35 dB` (Y vs Cr).
- **Kebenaran Ekstraksi:** Seluruh kanal mencapai **NCC = 1.0000** dan **BER = 0.0000** pada kondisi tanpa serangan. Dengan demikian, seluruh kanal seri pada ekstraksi tanpa serangan dan perbedaan ketahanan hanya dapat dinilai melalui skenario serangan.

---

## 4. Tingkat 1 — Perbandingan Kanal Ruang Warna RGB

Rata-rata metrik ketahanan dihitung atas 8 kombinasi serangan–parameter untuk kanal R, G, dan B:

| Kanal | PSNR No Attack (dB) | SSIM No Attack | Rata-rata NCC (8 Serangan) | Rata-rata BER (8 Serangan) |
|---|---|---|---|---|
| **R** | 47.56 | 0.9972 | **0.5030** | **0.2495** |
| **G** | **47.61** | **0.9979** | 0.4771 | 0.2615 |
| **B** | 47.57 | 0.9978 | 0.4744 | 0.2605 |

**Kesimpulan Tingkat 1 (RGB):**
- **Berdasarkan ketahanan ekstraksi:** Kanal **R** menempati posisi terbaik pada ruang warna RGB dengan rata-rata NCC tertinggi (`0.5030`) dan BER terendah (`0.2495`), unggul terutama pada Median Filtering 3×3 (`NCC = 0.5416`) dan Gaussian 0.001 (`NCC = 0.8510`).
- **Berdasarkan kualitas citra:** Kanal **G** sedikit lebih unggul (`47.61 dB`, `SSIM = 0.9979`), meskipun selisihnya dengan R (`47.56 dB`) dan B (`47.57 dB`) sangat kecil (`< 0.06 dB`).
- Secara keseluruhan dalam ruang warna RGB, **kanal R** memberikan performa ketahanan paling konsisten pada skenario pengujian yang digunakan.

---

## 5. Tingkat 2 — Perbandingan Kanal Ruang Warna YCbCr

Rata-rata metrik ketahanan dihitung atas 8 kombinasi serangan–parameter untuk kanal Y, Cb, dan Cr:

| Kanal | PSNR No Attack (dB) | SSIM No Attack | Rata-rata NCC (8 Serangan) | Rata-rata BER (8 Serangan) |
|---|---|---|---|---|
| **Y** | **47.68** | **0.9976** | 0.4959 | 0.2526 |
| **Cb** | 46.68 | 0.9924 | **0.5674** | **0.2297** |
| **Cr** | 46.34 | 0.9906 | 0.5609 | 0.2330 |

**Kesimpulan Tingkat 2 (YCbCr):**
- **Berdasarkan ketahanan ekstraksi:** Kanal **Cb** merupakan yang terbaik pada ruang warna YCbCr dengan rata-rata NCC tertinggi (`0.5674`) dan BER terendah (`0.2297`), diikuti sangat dekat oleh kanal **Cr** (`NCC = 0.5609`, `BER = 0.2330`). Keduanya unggul jauh di atas kanal luminansi **Y** (`NCC = 0.4959`, `BER = 0.2526`), terutama karena ketahanan yang jauh lebih tinggi pada Median Filtering (`Cb NCC = 0.8790` pada 3×3; `Cr NCC = 0.8576`) dan JPEG Compression quality 50 (`Cr NCC = 1.0000`, `Cb NCC = 0.9958`).
- **Berdasarkan kualitas citra:** Kanal **Y** memiliki imperceptibility terbaik (`47.68 dB`, `SSIM = 0.9976`), sekitar `1.00–1.35 dB` lebih tinggi dibanding Cb dan Cr.

---

## 6. Tingkat 3 — Perbandingan RGB vs YCbCr (Keenam Kanal)

Membandingkan kanal terbaik RGB (**R**) dengan kanal terbaik YCbCr (**Cb** dan **Cr**), serta seluruh keenam kanal:

| Peringkat Ketahanan | Kanal | Ruang Warna | Rata-rata NCC | Rata-rata BER | PSNR No Attack (dB) | SSIM No Attack |
|---|---|---|---|---|---|---|
| 1 | **Cb** | YCbCr | **0.5674** | **0.2297** | 46.68 | 0.9924 |
| 2 | **Cr** | YCbCr | 0.5609 | 0.2330 | 46.34 | 0.9906 |
| 3 | **R** | RGB | 0.5030 | 0.2495 | 47.56 | 0.9972 |
| 4 | **Y** | YCbCr | 0.4959 | 0.2526 | **47.68** | 0.9976 |
| 5 | **G** | RGB | 0.4771 | 0.2615 | 47.61 | **0.9979** |
| 6 | **B** | RGB | 0.4744 | 0.2605 | 47.57 | 0.9978 |

**Temuan Utama RGB vs YCbCr:**
- Kanal krominans YCbCr (**Cb** dan **Cr**) unggul atas seluruh kanal RGB (termasuk kanal terbaik RGB yaitu **R**) sebesar **+0.0644** pada rata-rata NCC dan **−0.0198** pada rata-rata BER.
- Sebaliknya, kanal luminansi **Y** menunjukkan perilaku ketahanan yang sangat mirip dengan kanal RGB (`NCC = 0.4959` vs `R = 0.5030`). Hal ini menunjukkan bahwa keunggulan ruang warna YCbCr pada eksperimen ini berasal dari sifat komponen **krominans (Cb, Cr)**, bukan dari komponen luminansi (Y).

---

## 7. Analisis Kanal Terbaik per Jenis Serangan

Berikut rincian performa untuk setiap dari 8 kombinasi serangan dan parameter:

| Serangan | Parameter | Terbaik (NCC) | Terbaik (BER) | Ruang Warna Unggul | Selisih Max–Min NCC | Interpretasi |
|---|---|---|---|---|---|---|
| **Gaussian Noise** | var = 0.001 | **R** (0.8510) | **R** (0.0693) | RGB (tipis) | 0.0255 | Semua kanal setara (~0.83–0.85); selisih sangat kecil. |
| **Gaussian Noise** | var = 0.005 | **B** (0.2266) | **R, Cr** (0.3838) | Seri / Tidak konklusif | 0.0255 | Semua kanal rusak berat (~0.20–0.23); tidak ada pemenang nyata. |
| **Salt & Pepper** | amount = 0.01 | **Cr** (0.5318) | **Cr** (0.2305) | YCbCr (tipis) | 0.0653 | Cr sedikit lebih baik dari R (0.4994), namun selisih masih moderat. |
| **Salt & Pepper** | amount = 0.03 | **Cr** (0.1052) | **Cr** (0.4443) | YCbCr (tipis) | 0.0796 | Seluruh kanal gagal mempertahankan watermark (BER ~0.44–0.49). |
| **JPEG Compression** | quality = 50 | **Cr** (1.0000) | **Cr** (0.0000) | **YCbCr** | 0.0254 | Semua kanal baik (≥0.97), namun **Cr sempurna (0 bit salah)** dan Cb (0.9958). |
| **JPEG Compression** | quality = 20 | **Cb** (0.7084) | **B** (0.1426) | Seri / Tipis | 0.0200 | Semua kanal mengalami degradasi serupa (NCC ~0.69–0.71). |
| **Median Filtering** | kernel = 3×3 | **Cb** (0.8790) | **Cb** (0.0596) | **YCbCr (nyata)** | **0.4895** | Keunggulan paling besar: Cb (0.879) & Cr (0.858) jauh di atas RGB/Y (0.390–0.542). |
| **Median Filtering** | kernel = 5×5 | **Cb** (0.3241) | **B** (0.4365) | YCbCr (NCC) / RGB (BER) | 0.2131 | Degradasi berat pada semua kanal; struktur korelasi Cb masih sedikit bertahan. |

> [!NOTE]
> Tidak ada satu kanal pun yang menjadi pemenang mutlak di semua jenis serangan. Keunggulan **Cb** dan **Cr** terkonsentrasi secara nyata pada **Median Filtering 3×3** dan **JPEG Compression quality 50**, sementara pada serangan noise acak (**Gaussian** dan **Salt & Pepper**), keenam kanal menunjukkan ketahanan yang relatif setara.

---

## 8. Analisis Trade-off: Imperceptibility (PSNR, SSIM) vs Robustness (NCC, BER)

Memilih kanal terbaik memerlukan pemisahan antara dua tujuan yang saling berhadapan (*trade-off*):

1. **Kanal Terbaik untuk Kualitas Citra (*Imperceptibility*):**
   - **Kanal Y** (`PSNR = 47.68 dB`, `SSIM = 0.9976`) dan **Kanal G** (`PSNR = 47.61 dB`, `SSIM = 0.9979`).
   - Kanal-kanal ini meminimalkan perubahan intensitas piksel relatif terhadap citra asli. Namun, kelemahannya adalah ketahanan yang lebih rendah terhadap filter spasial seperti Median Filtering 3×3 (`NCC = 0.5174` untuk Y; `0.4716` untuk G).

2. **Kanal Terbaik untuk Ketahanan Ekstraksi (*Robustness*):**
   - **Kanal Cb** (rata-rata `NCC = 0.5674`, rata-rata `BER = 0.2297`) dan **Kanal Cr** (rata-rata `NCC = 0.5609`, rata-rata `BER = 0.2330`).
   - Keduanya memiliki penurunan `PSNR_channel` sekitar `1.00–1.35 dB` dibanding kanal Y, namun tetap berada jauh di atas ambang batas kualitas visual yang baik (`> 46 dB`, `SSIM > 0.99`).

3. **Keseimbangan Terbaik (*Trade-off*):**
   - Berdasarkan skenario pengujian yang digunakan, **kanal Cb** menawarkan keseimbangan paling optimal antara kualitas citra dan ketahanan ekstraksi: kehilangan PSNR hanya `1.00 dB` dibanding kanal Y (`46.68 dB` vs `47.68 dB`), tetapi memperoleh peningkatan ketahanan yang sangat besar pada Median Filtering (`+0.36` NCC) dan tetap mempertahankan `NCC = 0.9958` pada JPEG quality 50.
   - **Kanal Cr** menjadi alternatif setara yang sangat kuat apabila prioritas utama adalah ketahanan sempurna terhadap kompresi JPEG ringan (`quality = 50`, `NCC = 1.0000`, `BER = 0.0000`).

---

## 9. Penjelasan Teoretis

1. **Karakteristik Ruang Warna RGB:**
   - Pada ruang warna RGB, informasi kecerahan (*luminance*) dan warna (*chrominance*) terdistribusi secara berkorelasi ke ketiga kanal R, G, dan B.
   - Modifikasi koefisien DCT pada salah satu kanal RGB langsung memengaruhi struktur tepi dan tekstur spasial pada kanal tersebut, sehingga operasi berbasis ketetanggaan seperti *Median Filtering* mudah menggeser nilai piksel yang membawa bit watermark.

2. **Karakteristik Ruang Warna YCbCr:**
   - Ruang warna YCbCr memisahkan informasi luminansi (**Y**) dari informasi krominansi biru (**Cb**) dan merah (**Cr**).
   - **Kanal Y** memuat hampir seluruh detail frekuensi tinggi dan tepi citra (serupa dengan citra grayscale), sehingga perilakunya terhadap serangan spasial dan noise menyerupai kanal RGB.
   - **Kanal Cb dan Cr** secara alami memiliki variasi spasial yang lebih halus (*smooth*) dan energi frekuensi tinggi yang lebih rendah pada citra alami seperti `4.2.03.png`. Ketika filter median 3×3 diterapkan pada bidang yang relatif homogen, perubahan nilai piksel akibat pengambilan median lokal jauh lebih kecil dibanding pada kanal Y, R, G, atau B yang penuh tekstur tajam. Hal inilah yang menjelaskan mengapa pada citra uji `4.2.03.png`, koefisien DWT-DCT pada Cb dan Cr lebih tahan terhadap *Median Filtering 3×3*.

---

## 10. Keterbatasan Penelitian

1. **Implementasi JPEG Compression per Kanal:**
   - Pada pipeline ini, serangan JPEG dijalankan secara independen pada masing-masing kanal 2D dalam mode grayscale (`"L"`), bukan pada citra RGB utuh dengan *chroma subsampling* (seperti 4:2:0) sebagaimana standar kompresi JPEG di dunia nyata.
   - Akibatnya, hasil ketahanan JPEG pada kanal **Cb** dan **Cr** (`NCC = 0.9958` dan `1.0000` pada `quality = 50`) bersifat **lebih optimistis** dan **tidak dapat digeneralisasi** sebagai bukti bahwa Cb/Cr akan selalu unggul pada kompresi JPEG RGB standar yang melakukan *downsampling* krominans.
2. **Cakupan Sampel Tunggal & Single-Run:**
   - Eksperimen pada `outputs_v3/` menggunakan satu citra host (`4.2.03.png`), satu watermark (`logo.png`), dan satu pengulangan (`n_repeats = 1`) dengan `seed = 42`.
   - Untuk serangan stokastik (Gaussian Noise dan Salt & Pepper), perbedaan kecil antar-kanal (`< 0.05` pada NCC) dapat dipengaruhi oleh variasi acak satu sampel dan tidak disertai uji signifikansi statistik.

---

## 11. Kesimpulan dan Rekomendasi Kanal Terbaik

Berdasarkan skenario pengujian yang digunakan pada citra host `4.2.03.png` dan watermark `logo.png` dengan `QIM Delta = 60.0`:

- **Kanal Terbaik di Ruang Warna RGB:** **Kanal R** (rata-rata `NCC = 0.5030`, `BER = 0.2495`), meskipun selisihnya dengan G dan B tidak terlalu besar.
- **Kanal Terbaik di Ruang Warna YCbCr:** **Kanal Cb** (rata-rata `NCC = 0.5674`, `BER = 0.2297`), diikuti sangat dekat oleh **Cr** (`NCC = 0.5609`, `BER = 0.2330`).
- **Kanal Terbaik Berdasarkan Kualitas Citra (*Imperceptibility*):** **Kanal Y** (`PSNR = 47.68 dB`, `SSIM = 0.9976`) dan **G** (`PSNR = 47.61 dB`, `SSIM = 0.9979`).
- **Kanal Terbaik Berdasarkan Ketahanan Ekstraksi (*Robustness*):** **Kanal Cb** secara keseluruhan lintas 8 kondisi serangan.
- **Rekomendasi Kanal Terbaik Keseluruhan (Trade-off):** **Kanal Cb** (dengan **Cr** sebagai alternatif sangat kompetitif) pada ruang warna YCbCr. Kanal Cb mempertahankan kualitas citra yang sangat baik (`PSNR = 46.68 dB`, `SSIM = 0.9924`) sekaligus memberikan ketahanan ekstraksi tertinggi secara keseluruhan, terutama pada serangan *Median Filtering 3×3* (`NCC = 0.8790`) dan *JPEG Compression* per-kanal (`NCC = 0.9958` pada Q50).

---

### Ringkasan Singkat untuk Bahan Pembahasan Laporan Penelitian

> Pada pengujian watermarking Hybrid DWT-DCT-QIM (Δ = 60,0) terhadap citra host `4.2.03.png` dan watermark `logo.png` (32×32 biner), seluruh enam kanal menghasilkan ekstraksi sempurna tanpa serangan (`NCC = 1,0000`, `BER = 0,0000`) dengan kualitas citra tinggi (`PSNR 46,34–47,68 dB`, `SSIM > 0,99`). Pada ruang warna RGB, kanal **R** mencatat rata-rata ketahanan terbaik (`NCC = 0,5030`, `BER = 0,2495`), sedangkan pada ruang warna YCbCr, kanal **Cb** menjadi yang paling tangguh (`NCC = 0,5674`, `BER = 0,2297`), diikuti oleh **Cr** (`NCC = 0,5609`). Secara keseluruhan pada skenario pengujian ini, ruang warna **YCbCr melalui kanal krominans Cb** memberikan keseimbangan terbaik antara kualitas visual dan ketahanan ekstraksi — unggul signifikan pada *Median Filtering 3×3* (`NCC = 0,8790` dibanding `0,3895–0,5416` pada kanal RGB dan Y) serta mencapai `NCC = 0,9958` pada JPEG `quality = 50`, meskipun interpretasi hasil JPEG perlu memperhatikan bahwa kompresi diterapkan per kanal grayscale tanpa *chroma subsampling*.
