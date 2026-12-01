# Laporan Analisis Eksperimen Watermarking Hybrid DWT-DCT-QIM

**Tanggal:** 27 November 2026  
**Versi Output:** `outputs_v3/`  
**Dibuat dari:** `experiment_summary.txt` dan CSV hasil eksperimen

---

## Konfigurasi Eksperimen

| Parameter | Nilai |
|---|---|
| Host image | `4.2.03.png` |
| Watermark image | `logo.png` |
| Ukuran watermark | 32 × 32 piksel |
| Preprocessing | Aspect-ratio preserving (white padding) |
| Metode | Hybrid DWT (Haar, level 1) – DCT (8×8) – QIM |
| Posisi koefisien DCT | (2, 3) |
| QIM Delta (Δ) | 60.0 |
| Kanal yang diuji | R, G, B (ruang warna RGB) dan Y, Cb, Cr (ruang warna YCbCr) |
| Serangan | Gaussian Noise, Salt & Pepper, JPEG Compression, Median Filtering |
| Variasi parameter per serangan | 2 |
| Ulangan per kombinasi (n) | 1 |
| Total skenario | 54 (6 No Attack + 48 With Attack) |
| Random seed | 42 (deterministik dan reproducible) |

> [!IMPORTANT]
> Seluruh hasil dalam laporan ini adalah **single-run** (n=1 per kombinasi parameter–kanal). Untuk serangan stokastik (Gaussian Noise dan Salt & Pepper), nilai NCC dan BER merupakan hasil satu eksekusi dengan seed deterministik, bukan rata-rata dari banyak ulangan. Interpretasi selisih kecil antar-kanal harus dilakukan dengan hati-hati.

---

## A. Imperceptibility — Kondisi No Attack (PSNR dan SSIM)

Metrik dihitung antara **citra host asli** dan **citra host yang telah disisipi watermark** (sebelum serangan).

| Ruang Warna | Kanal | PSNR Kanal (dB) | SSIM Kanal | NCC | BER |
|---|---|---|---|---|---|
| RGB | R | 47.56 | 0.9972 | 1.0000 | 0.0000 |
| RGB | G | 47.61 | 0.9979 | 1.0000 | 0.0000 |
| RGB | B | 47.57 | 0.9978 | 1.0000 | 0.0000 |
| YCbCr | Y | **47.68** | 0.9976 | 1.0000 | 0.0000 |
| YCbCr | Cb | 46.68 | 0.9924 | 1.0000 | 0.0000 |
| YCbCr | Cr | 46.34 | **0.9906** | 1.0000 | 0.0000 |

**Temuan:**

- **PSNR tertinggi:** Kanal Y (47.68 dB), diikuti oleh G (47.61 dB) dan B (47.57 dB).
- **PSNR terendah:** Kanal Cr (46.34 dB). Selisih tertinggi–terendah = **1.35 dB**.
- **SSIM tertinggi:** Kanal G (0.9979). **SSIM terendah:** Kanal Cr (0.9906). Selisih = 0.0073.
- **NCC dan BER No Attack:** Seluruh enam kanal menghasilkan NCC = 1.0000 dan BER = 0.0000, mengkonfirmasi bahwa embedding dan extraction berjalan sempurna tanpa serangan — syarat minimum kebenaran implementasi terpenuhi.
- Kanal Cb dan Cr memiliki PSNR sedikit lebih rendah (~46.3–46.7 dB) dibanding kanal RGB dan Y (~47.6–47.7 dB). Hal ini karena komponen krominans memiliki rentang nilai dan struktur spasial yang berbeda dari luma, sehingga embedding dengan Δ=60 memberikan distorsi relatif sedikit lebih besar secara per-piksel.
- Seluruh nilai PSNR > 40 dB dan SSIM > 0.99 menunjukkan imperceptibility yang baik pada semua kanal.

---

## B. Robustness — Hasil NCC dan BER per Kanal per Serangan

Metrik NCC dan BER dihitung antara **watermark biner 32×32 hasil preprocessing** dan **watermark yang diekstraksi setelah serangan**. PSNR dan SSIM after-attack dihitung antara **citra host asli** dan **citra host yang telah diserang**.

### B.1 Gaussian Noise

| Kanal | NCC (var=0.001) | NCC (var=0.005) | BER (var=0.001) | BER (var=0.005) |
|---|---|---|---|---|
| R | 0.8510 | 0.2248 | 0.0693 | 0.3838 |
| G | 0.8316 | 0.2094 | 0.0781 | 0.3896 |
| B | 0.8255 | 0.2266 | 0.0811 | 0.3848 |
| Y | 0.8436 | 0.2060 | 0.0723 | 0.3926 |
| Cb | 0.8374 | 0.2011 | 0.0752 | 0.3965 |
| Cr | 0.8394 | 0.2248 | 0.0742 | 0.3838 |

**Analisis:**
- Pada variance rendah (0.001): seluruh kanal masih mempertahankan NCC ~0.83–0.85 dan BER ~0.07–0.08. Perbedaan antar-kanal sangat kecil (selisih NCC < 0.026, selisih BER < 0.012).
- Pada variance tinggi (0.005): semua kanal mengalami degradasi signifikan — NCC turun ke ~0.20–0.23, BER naik ke ~0.38–0.40. Watermark sulit dipulihkan dari noise sekuat ini.
- **Tidak ada kanal yang secara konsisten unggul** untuk serangan Gaussian. Selisih antar-kanal berada di bawah ambang yang dapat diinterpretasikan secara bermakna tanpa replikasi lebih lanjut.

### B.2 Salt & Pepper Noise

| Kanal | NCC (amount=0.01) | NCC (amount=0.03) | BER (amount=0.01) | BER (amount=0.03) |
|---|---|---|---|---|
| R | 0.4994 | 0.0608 | 0.2422 | 0.4746 |
| G | 0.4985 | 0.0256 | 0.2422 | 0.4912 |
| B | 0.4665 | 0.0470 | 0.2578 | 0.4785 |
| Y | 0.5092 | 0.0329 | 0.2373 | 0.4834 |
| Cb | 0.5167 | 0.0768 | 0.2354 | 0.4609 |
| Cr | **0.5318** | **0.1052** | **0.2305** | **0.4443** |

**Analisis:**
- Pada amount=0.01: NCC ~0.47–0.53 untuk semua kanal. Kanal Cr sedikit lebih baik (NCC=0.5318), namun selisih terhadap kanal lain kecil.
- Pada amount=0.03: semua kanal mengalami degradasi parah. NCC turun ke 0.03–0.11; BER mendekati 0.5 (hampir acak). Kanal Cr kembali sedikit lebih baik (NCC=0.1052, BER=0.4443), namun perbedaan belum konklusif tanpa replikasi.
- Serangan S&P dengan density 3% terbukti sangat merusak watermark pada Δ=60.

### B.3 JPEG Compression

| Kanal | NCC (quality=50) | NCC (quality=20) | BER (quality=50) | BER (quality=20) |
|---|---|---|---|---|
| R | 0.9768 | 0.6905 | 0.0107 | 0.1465 |
| G | 0.9746 | 0.6943 | 0.0117 | 0.1475 |
| B | 0.9852 | 0.6983 | 0.0068 | 0.1426 |
| Y | 0.9811 | 0.6884 | 0.0088 | 0.1504 |
| Cb | 0.9958 | 0.7084 | 0.0020 | 0.1533 |
| **Cr** | **1.0000** | 0.6891 | **0.0000** | 0.1650 |

**Analisis:**
- **JPEG quality=50:** Semua kanal menunjukkan robustness sangat tinggi (NCC ≥ 0.97). Kanal **Cr mencapai NCC=1.0000 dan BER=0.0000** — ekstraksi sempurna meskipun telah dikompres. Kanal Cb hampir sama baiknya (NCC=0.9958, BER=0.0020).
- **JPEG quality=20:** Semua kanal mengalami degradasi serupa (NCC ~0.69–0.71, BER ~0.14–0.17). Perbedaan antar-kanal kecil (selisih NCC < 0.02).
- Kanal Cb dan Cr unggul pada JPEG quality=50. Ini berkaitan dengan karakteristik spasial citra krominans dan mekanisme kompresi JPEG per kanal (lihat Keterbatasan pada Bagian F).

### B.4 Median Filtering

| Kanal | NCC (kernel=3) | NCC (kernel=5) | BER (kernel=3) | BER (kernel=5) |
|---|---|---|---|---|
| R | 0.5416 | 0.1790 | 0.2256 | 0.4434 |
| G | 0.4716 | 0.1111 | 0.2607 | 0.4707 |
| B | 0.3895 | 0.1569 | 0.2959 | 0.4365 |
| Y | 0.5174 | 0.1883 | 0.2334 | 0.4424 |
| **Cb** | **0.8790** | 0.3241 | **0.0596** | 0.4551 |
| **Cr** | **0.8576** | 0.2391 | **0.0703** | 0.4961 |

**Analisis:**
- **Median kernel=3:** Kanal Cb dan Cr menunjukkan keunggulan sangat signifikan (NCC 0.88 dan 0.86 vs RGB dan Y yang hanya 0.39–0.54). Ini adalah perbedaan antar-kanal paling menonjol dalam seluruh eksperimen.
- **Median kernel=5:** Degradasi parah pada semua kanal (NCC 0.11–0.32). Cb tetap lebih baik (NCC=0.3241), namun keunggulan menyusut dibanding kernel=3.
- **Alasan keunggulan Cb/Cr:** Komponen krominans `4.2.03.png` memiliki konten spasial yang lebih halus (smooth). Median filter kernel=3 kurang mengubah nilai piksel yang sudah hampir seragam di area krominans, sehingga koefisien watermark yang disisipkan lebih tahan terhadap rata-rata lokal. Pada kernel=5, efek ini berkurang karena area smoothing lebih luas.
- Kanal B menunjukkan performa terendah di antara RGB untuk Median 3×3 (NCC=0.3895, BER=0.2959).

---

## C. Analisis Kanal Terbaik

### C.1 Berdasarkan NCC Tertinggi per Serangan+Parameter

| Serangan | Parameter | Kanal Terbaik | NCC Terbaik | Catatan |
|---|---|---|---|---|
| Gaussian | var=0.001 | R | 0.8510 | Selisih antar-kanal sangat kecil (<0.026) |
| Gaussian | var=0.005 | B, Cr | 0.2266, 0.2248 | Selisih antar-kanal sangat kecil (<0.027) |
| Salt & Pepper | amount=0.01 | Cr | 0.5318 | Selisih kecil (<0.067); tidak konklusif |
| Salt & Pepper | amount=0.03 | Cr | 0.1052 | Semua kanal rendah; Cr sedikit lebih baik |
| JPEG | quality=50 | **Cr** | **1.0000** | Perbedaan nyata; Cr dan Cb superior |
| JPEG | quality=20 | Cb | 0.7084 | Selisih antar-kanal kecil (<0.020) |
| Median | kernel=3 | **Cb** | **0.8790** | Perbedaan besar vs RGB/Y (selisih >0.34) |
| Median | kernel=5 | Cb | 0.3241 | Cb masih lebih baik, namun semua kanal rendah |

### C.2 Berdasarkan BER Terendah per Serangan+Parameter

| Serangan | Parameter | Kanal Terbaik | BER Terendah | Catatan |
|---|---|---|---|---|
| Gaussian | var=0.001 | R | 0.0693 | Selisih antar-kanal sangat kecil |
| Gaussian | var=0.005 | R, Cr | 0.3838 | Selisih sangat kecil |
| Salt & Pepper | amount=0.01 | Cr | 0.2305 | Cr sedikit lebih baik |
| Salt & Pepper | amount=0.03 | Cr | 0.4443 | Semua kanal mendekati 0.5 |
| JPEG | quality=50 | **Cr** | **0.0000** | Ekstraksi sempurna; Cb (0.0020) juga sangat baik |
| JPEG | quality=20 | B | 0.1426 | Selisih antar-kanal kecil |
| Median | kernel=3 | **Cb** | **0.0596** | Jauh lebih baik dari RGB/Y |
| Median | kernel=5 | B | 0.4365 | Semua kanal tinggi; perbedaan kecil |

### C.3 Ringkasan Keunggulan Kanal

| Kanal | Keunggulan |
|---|---|
| **Cr** | JPEG quality=50: NCC=1.0000, BER=0.0000. Sedikit lebih baik untuk S&P. |
| **Cb** | Median kernel=3: NCC=0.8790 (terbaik). Rata-rata JPEG juga sangat baik. |
| R, G, B, Y | Tidak memiliki keunggulan konsisten atas kanal lain pada serangan apapun. |

> [!NOTE]
> Untuk Gaussian dan Salt & Pepper, **tidak ada kanal yang secara konsisten unggul secara signifikan**. Selisih NCC antar-kanal untuk kedua jenis serangan ini < 0.07, yang terlalu kecil untuk dinyatakan bermakna dari eksperimen single-run.

---

## D. Analisis Trade-off: Imperceptibility vs. Robustness

### D.1 Trade-off per Kanal

| Kanal | PSNR Embedding (dB) | SSIM Embedding | Robustness JPEG Q50 (NCC) | Robustness Median 3 (NCC) |
|---|---|---|---|---|
| R | 47.56 | 0.9972 | 0.9768 | 0.5416 |
| G | 47.61 | 0.9979 | 0.9746 | 0.4716 |
| B | 47.57 | 0.9978 | 0.9852 | 0.3895 |
| Y | **47.68** | 0.9976 | 0.9811 | 0.5174 |
| Cb | 46.68 | 0.9924 | 0.9958 | **0.8790** |
| Cr | 46.34 | **0.9906** | **1.0000** | 0.8576 |

**Temuan Trade-off:**

- **Imperceptibility:** Kanal Y, G, B, R memiliki PSNR lebih tinggi (47.57–47.68 dB), sedangkan Cb dan Cr sedikit lebih rendah (46.34–46.68 dB). Selisih < 1.35 dB — secara persepsi visual **perbedaannya sangat kecil**, dan seluruh kanal berada di atas ambang yang dapat diterima (> 40 dB).

- **Robustness JPEG:** Cr dan Cb jauh lebih tangguh pada JPEG quality=50. Cr mempertahankan watermark secara sempurna, sementara kanal RGB dan Y memiliki NCC ~0.97–0.99 (masih sangat baik, namun ada beberapa bit yang salah).

- **Robustness Median:** Perbedaan paling dramatis. Cb dan Cr (NCC ~0.86–0.88) vs RGB/Y (NCC ~0.39–0.54). Ini adalah keunggulan robustness yang nyata, diperoleh dengan pengorbanan imperceptibility yang sangat kecil.

- **Robustness Gaussian dan S&P:** Semua kanal setara. Tidak ada keuntungan dari pemilihan kanal untuk jenis serangan ini.

### D.2 Kesimpulan Trade-off

| Kriteria | Kanal yang Disarankan | Alasan |
|---|---|---|
| Imperceptibility tertinggi | Y atau G | PSNR tertinggi (47.68 dan 47.61 dB) |
| Robustness JPEG terbaik | Cr | NCC=1.0000 pada quality=50 |
| Robustness Median terbaik | Cb | NCC=0.8790 pada kernel=3 |
| **Trade-off terbaik secara keseluruhan** | **Cb atau Cr** | PSNR masih > 46 dB (sangat dapat diterima), dengan keunggulan robustness nyata pada JPEG dan Median |

> [!TIP]
> Jika tujuan aplikasi adalah ketahanan terhadap kompresi JPEG, **kanal Cr** adalah pilihan terbaik. Jika ketahanan terhadap median filtering diprioritaskan, **kanal Cb** unggul. Untuk ketahanan terhadap noise acak (Gaussian, S&P), pemilihan kanal tidak membuat perbedaan signifikan.

---

## E. Perbandingan dengan outputs_v2 (n_repeats=5)

`outputs_v2/` menggunakan konfigurasi yang **identik** dengan `outputs_v3/` (Δ=60, attack params sama, seed base=42), tetapi dengan **n_repeats=5** untuk serangan stokastik (Gaussian dan Salt & Pepper). JPEG dan Median bersifat deterministik sehingga hasilnya identik antara kedua versi.

### E.1 JPEG dan Median — Identik

JPEG dan Median Filtering tidak melibatkan randomness, sehingga hasil `outputs_v2/` dan `outputs_v3/` **sepenuhnya identik**:

| Serangan | Parameter | Kanal | NCC (v2, n=5) | NCC (v3, n=1) | Selisih |
|---|---|---|---|---|---|
| JPEG | quality=50 | Cr | 1.0000 | 1.0000 | 0.0000 |
| JPEG | quality=20 | Cb | 0.7084 | 0.7084 | 0.0000 |
| Median | kernel=3 | Cb | 0.8790 | 0.8790 | 0.0000 |
| Median | kernel=5 | Cb | 0.3241 | 0.3241 | 0.0000 |

### E.2 Gaussian Noise — Single Run vs. Rata-rata 5 Ulangan

Nilai `outputs_v3/` menggunakan repeat_index=0 (seed terderivasi dari base seed 42). Nilai `outputs_v2/` merupakan rata-rata dari 5 ulangan dengan repeat_index 0–4.

| Kanal | NCC v3 (n=1, var=0.001) | NCC v2 (n=5, var=0.001) | Selisih | NCC v3 (n=1, var=0.005) | NCC v2 (n=5, var=0.005) | Selisih |
|---|---|---|---|---|---|---|
| R | 0.8510 | 0.8507 | +0.0003 | 0.2248 | 0.2324 | −0.0076 |
| G | 0.8316 | 0.8490 | −0.0174 | 0.2094 | 0.2207 | −0.0113 |
| B | 0.8255 | 0.8512 | −0.0257 | 0.2266 | 0.2290 | −0.0024 |
| Y | 0.8436 | 0.8610 | −0.0174 | 0.2060 | 0.2183 | −0.0123 |
| Cb | 0.8374 | 0.8599 | −0.0225 | 0.2011 | 0.2140 | −0.0129 |
| Cr | 0.8394 | 0.8605 | −0.0211 | 0.2248 | 0.2255 | −0.0007 |

### E.3 Salt & Pepper — Single Run vs. Rata-rata 5 Ulangan

| Kanal | NCC v3 (n=1, amt=0.01) | NCC v2 (n=5, amt=0.01) | Selisih | NCC v3 (n=1, amt=0.03) | NCC v2 (n=5, amt=0.03) | Selisih |
|---|---|---|---|---|---|---|
| R | 0.4994 | 0.5006 | −0.0012 | 0.0608 | 0.0862 | −0.0254 |
| G | 0.4985 | 0.5058 | −0.0073 | 0.0256 | 0.0981 | −0.0725 |
| B | 0.4665 | 0.4830 | −0.0165 | 0.0470 | 0.0815 | −0.0345 |
| Y | 0.5092 | 0.5223 | −0.0131 | 0.0329 | 0.1111 | −0.0782 |
| Cb | 0.5167 | 0.5385 | −0.0218 | 0.0768 | 0.1202 | −0.0434 |
| Cr | 0.5318 | 0.5378 | −0.0060 | 0.1052 | 0.0957 | +0.0095 |

### E.4 Interpretasi Perbandingan

> [!NOTE]
> Perbedaan antara `outputs_v3/` (n=1) dan `outputs_v2/` (n=5) untuk Gaussian dan S&P adalah wajar dan merupakan **variasi sampling**, bukan indikasi bug atau perubahan konfigurasi.

- **Gaussian var=0.001:** Selisih NCC antara single-run dan rata-rata 5 ulangan berkisar 0.0003–0.0257. Pola umum konsisten: semua kanal NCC ~0.83–0.86.
- **Gaussian var=0.005:** Selisih kecil (≤ 0.013). Pola umum konsisten: semua kanal NCC ~0.20–0.23.
- **S&P amount=0.01:** Selisih ≤ 0.022. Konsisten.
- **S&P amount=0.03:** Selisih lebih besar (hingga 0.078) karena pada noise density tinggi, variasi antar-seed lebih besar. Nilai v2 (rata-rata 5 ulangan) lebih stabil dan representatif. Rata-rata v2 juga lebih tinggi daripada v3 pada sebagian besar kanal — ini menunjukkan bahwa single-run dapat underestimate performa rata-rata untuk serangan noise berat.
- **Kesimpulan:** Untuk analisis yang lebih andal pada serangan stokastik, disarankan menggunakan data `outputs_v2/` (n=5) sebagai referensi utama. `outputs_v3/` valid untuk analisis referensi cepat dengan seed deterministik.

---

## F. Keterbatasan Implementasi

### F.1 JPEG Compression per Kanal

Implementasi kompresi JPEG pada eksperimen ini dilakukan **per kanal secara terpisah** dalam mode grayscale (`"L"`). Ini berbeda dari JPEG standar yang:
- Memproses gambar RGB secara keseluruhan.
- Melakukan downsampling krominans (chroma subsampling 4:2:0 atau 4:2:2) yang secara agresif mengurangi resolusi kanal Cb dan Cr.

**Implikasi:** Hasil robustness JPEG pada kanal Cb dan Cr dalam eksperimen ini **lebih optimistis** daripada yang akan dialami dalam skenario JPEG RGB dunia nyata. Pada JPEG RGB sesungguhnya, chroma subsampling akan memberikan tekanan lebih besar pada kanal Cb/Cr. Interpretasi hasil JPEG harus mempertimbangkan keterbatasan ini.

### F.2 Cakupan Eksperimen

- Eksperimen hanya menggunakan **1 host image** (`4.2.03.png`) dan **1 watermark image** (`logo.png`). Kesimpulan tidak dapat digeneralisasi ke gambar lain tanpa pengujian tambahan.
- Tidak ada uji signifikansi statistik. Selisih kecil antar-kanal (< 0.05 pada NCC) tidak dapat disimpulkan sebagai perbedaan bermakna.
- Serangan stokastik dijalankan satu kali (n=1); untuk analisis lebih andal, disarankan menggunakan `outputs_v2/` (n=5).

### F.3 Skala Variance Gaussian Noise

Variance Gaussian dalam eksperimen menggunakan **skala [0, 1]** (normalized). Nilai 0.001 dan 0.005 relatif kecil — ini sesuai dengan tingkat noise rendah hingga sedang pada citra yang dinormalisasi. Penting untuk tidak menafsirkan nilai ini sebagai variance dalam skala piksel [0, 255].

---

## G. Ringkasan Eksekutif

| Aspek | Temuan Utama |
|---|---|
| **Embedding berhasil** | NCC=1.0, BER=0 untuk semua kanal tanpa serangan |
| **Imperceptibility** | PSNR 46.34–47.68 dB, SSIM 0.9906–0.9979; seluruh kanal sangat baik |
| **JPEG robustness** | Sangat baik (Q50); Cr terbaik (NCC=1.0, BER=0); semua kanal NCC≥0.97 |
| **Median robustness** | Cb dan Cr jauh unggul atas RGB/Y pada kernel=3 (NCC ~0.88 vs ~0.39–0.54) |
| **Gaussian/S&P robustness** | Semua kanal setara; serangan berat (var=0.005, amt=0.03) merusak semua kanal |
| **Kanal terbaik secara trade-off** | **Cb atau Cr**: PSNR masih > 46 dB, unggul signifikan pada JPEG dan Median |
| **Rekomendasi kanal** | Cr (JPEG fokus) atau Cb (Median fokus); untuk aplikasi umum: keduanya lebih baik dari RGB |
| **Konsistensi dengan outputs_v2** | Pola konsisten; perbedaan nilai kecil wajar (variasi sampling, single vs. rata-rata 5 ulangan) |

---

*Laporan ini dihasilkan dari data `outputs_v3/metrics/experiment_summary.txt` dan file CSV terkait. Untuk data lengkap per baris eksperimen, lihat `experiment_results.csv`. Untuk ringkasan per serangan dan parameter, lihat `summary_with_attack.csv` dan `summary_by_attack.csv`.*
