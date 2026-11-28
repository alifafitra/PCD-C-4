# DRAFT ACUAN PAPER — Analisis Performa Watermarking Citra Digital Berbasis Hybrid DWT-DCT-QIM pada Ruang Warna RGB dan YCbCr

> **Status Dokumen:** Draft Acuan Internal  
> **Tanggal Dibuat:** 28 November 2026  
> **Sumber Data:** Kode program aktual, `config.py`, modul `modules/`, dan hasil eksperimen di `outputnew/metrics/`  
> **Catatan:** Seluruh angka dan parameter dalam dokumen ini diverifikasi langsung dari implementasi kode dan data eksperimen. Angka yang tidak dapat diverifikasi ditandai secara eksplisit.

---

## 1. Gambaran Umum Penelitian

### 1.1 Definisi Digital Image Watermarking

*Digital image watermarking* adalah teknik penyematan informasi tersembunyi (*embedded information*) ke dalam citra digital sehingga keberadaan informasi tersebut tidak mudah terdeteksi secara visual, namun dapat diekstraksi kembali untuk tujuan verifikasi kepemilikan, autentikasi, atau pelacakan distribusi konten.

Berbeda dengan *steganography* yang umumnya berfokus pada kapasitas penyembunyian data, watermarking menekankan pada **ketahanan** (*robustness*) terhadap berbagai manipulasi dan pemrosesan citra, sambil tetap mempertahankan **ketidakkasat-mataan** (*imperceptibility*) agar kualitas citra host tidak terganggu secara signifikan.

### 1.2 Permasalahan yang Ingin Diselesaikan

Penelitian ini berfokus pada dua tantangan utama yang saling bertentangan dalam watermarking:

1. **Imperceptibility vs. Robustness:** Semakin kuat informasi watermark disisipkan, semakin besar potensi degradasi kualitas citra. Sebaliknya, semakin halus penyisipan, semakin rentan terhadap serangan.
2. **Pemilihan Kanal Warna yang Optimal:** Citra digital memiliki beberapa representasi ruang warna. Pemilihan kanal yang tepat untuk penyisipan watermark berpengaruh signifikan terhadap imperceptibility maupun robustness.

### 1.3 Fokus Eksperimen

Penelitian ini mengimplementasikan dan mengevaluasi skema **Blind Watermarking** berbasis Hybrid DWT-DCT-QIM pada **enam kanal warna** dari dua ruang warna berbeda (RGB dan YCbCr), kemudian menguji ketahanannya terhadap **empat jenis serangan** dengan masing-masing dua variasi parameter. Total skenario yang dijalankan: **54 skenario** dengan satu kali pengulangan per kombinasi.

### 1.4 Hal yang Dianalisis

- Kualitas imperceptibility setelah embedding pada masing-masing kanal (PSNR dan SSIM).
- Ketahanan ekstraksi watermark setelah berbagai jenis serangan (NCC dan BER).
- Perbandingan performa antara kanal RGB (R, G, B) dan kanal YCbCr (Y, Cb, Cr).
- Pengaruh intensitas parameter serangan terhadap kualitas ekstraksi.
- Trade-off robustness dan imperceptibility pada enam kanal.

---

## 2. Latar Belakang

### 2.1 Perkembangan Citra Digital

Perkembangan teknologi informasi dan jaringan digital telah mendorong penyebaran konten citra digital secara masif. Citra digital kini digunakan dalam berbagai domain, mulai dari fotografi pribadi, jurnalistik, periklanan, hingga dokumentasi medis dan akademik. Kemudahan reproduksi dan distribusi konten digital membawa konsekuensi serius: konten dapat disalin, dimodifikasi, dan didistribusikan ulang tanpa sepengetahuan pemilik aslinya.

### 2.2 Permasalahan Perlindungan Kepemilikan

Ketiadaan mekanisme perlindungan yang melekat (*embedded protection*) pada citra digital membuat klaim kepemilikan menjadi sulit dibuktikan secara teknis. Metode konvensional seperti metadata atau *copyright notice* dapat dihapus atau dimodifikasi dengan mudah.

### 2.3 Digital Image Watermarking sebagai Pendekatan

*Digital image watermarking* hadir sebagai pendekatan yang menyematkan informasi kepemilikan langsung ke dalam data piksel citra, sehingga informasi tersebut tetap terbawa bahkan setelah konten didistribusikan atau diproses ulang.

### 2.4 Transformasi Domain dalam Watermarking

Watermarking berbasis domain transformasi (*transform domain*) umumnya lebih tahan terhadap serangan pemrosesan citra dibanding watermarking berbasis domain spasial, karena informasi disisipkan pada koefisien frekuensi yang lebih stabil terhadap distorsi. Dua transformasi yang umum digunakan adalah **Discrete Wavelet Transform (DWT)** dan **Discrete Cosine Transform (DCT)**.

### 2.5 Kombinasi Hybrid DWT-DCT

Kombinasi DWT dan DCT memanfaatkan keunggulan keduanya secara sinergis: DWT menyediakan analisis multi-resolusi yang baik dan lokalisasi ruang-frekuensi, sementara DCT memberikan kompaksi energi yang efisien dalam blok-blok lokal. Penelitian ini menggunakan pendekatan hybrid dengan menerapkan DCT pada subband LL hasil DWT, sehingga embedding dilakukan pada domain yang menggabungkan keunggulan keduanya.

### 2.6 Quantization Index Modulation (QIM)

QIM adalah teknik embedding yang deterministik dan mendukung blind extraction — watermark dapat diekstraksi tanpa membutuhkan citra host asli. Properti ini penting dalam aplikasi dunia nyata karena proses verifikasi dapat dilakukan secara mandiri oleh pihak penerima.

### 2.7 Pentingnya Pengujian pada Berbagai Kanal Warna

Komponen warna yang berbeda memiliki karakteristik spasial dan frekuensi yang berbeda pula. Kanal luminansi (Y) lebih sensitif terhadap persepsi visual manusia, sedangkan kanal krominans (Cb, Cr) kurang sensitif secara visual. Perbedaan ini berdampak pada bagaimana embedding mempengaruhi kualitas citra dan seberapa rentan watermark terhadap serangan yang berbeda.

### 2.8 Alasan Dilakukannya Penelitian

Penelitian ini bertujuan memberikan analisis komparatif empiris yang terukur antara enam kanal warna pada dua ruang warna berbeda, dengan pengujian menggunakan empat jenis serangan yang representatif. Hasil penelitian diharapkan dapat memberikan panduan pemilihan kanal yang optimal berdasarkan kebutuhan aplikasi (apakah lebih mengutamakan kualitas citra atau ketahanan terhadap jenis serangan tertentu).

---

## 3. Rumusan Masalah

Berdasarkan latar belakang di atas, rumusan masalah yang dapat dijawab melalui eksperimen ini adalah:

1. Bagaimana cara mengimplementasikan skema blind watermarking berbasis Hybrid DWT-DCT-QIM pada citra digital dengan enam kanal warna (R, G, B, Y, Cb, Cr)?
2. Bagaimana perbandingan kualitas imperceptibility (PSNR dan SSIM) antara kanal RGB dan kanal YCbCr setelah penyisipan watermark dengan parameter QIM Δ = 60.0?
3. Bagaimana ketahanan watermark (NCC dan BER) pada masing-masing kanal setelah mengalami serangan Gaussian Noise, Salt and Pepper Noise, JPEG Compression, dan Median Filtering dengan variasi parameter yang telah ditentukan?
4. Kanal warna mana yang menunjukkan performa terbaik secara keseluruhan berdasarkan trade-off imperceptibility dan robustness?

---

## 4. Tujuan Penelitian

1. Mengimplementasikan pipeline watermarking Hybrid DWT-DCT-QIM yang sepenuhnya otomatis dan dapat direproduksi pada enam kanal warna.
2. Mengukur dan membandingkan imperceptibility (PSNR dan SSIM) pada kondisi no attack untuk keenam kanal.
3. Mengukur dan membandingkan robustness (NCC dan BER) setelah empat jenis serangan dengan masing-masing dua variasi parameter.
4. Mengidentifikasi kanal dengan performa terbaik untuk setiap jenis serangan dan secara keseluruhan.
5. Menganalisis trade-off antara imperceptibility dan robustness pada masing-masing kanal warna.
6. Mendokumentasikan keterbatasan implementasi, khususnya terkait pengujian JPEG per kanal grayscale.

---

## 5. Batasan Penelitian

Berdasarkan implementasi aktual yang terverifikasi dari kode program:

| Aspek | Batasan |
|---|---|
| **Metode watermarking** | Hybrid DWT-DCT dengan QIM (bukan DCT murni atau DWT murni) |
| **Transformasi** | DWT Haar level 1; DCT blok 8×8 |
| **Teknik embedding** | Uniform Scalar QIM (Dither Modulation), satu bit per koefisien |
| **Citra host** | Satu citra: `4.2.03.png` (512×512 RGB) |
| **Citra watermark** | Satu citra: `logo.png`, diproses ke biner 32×32 |
| **Kanal warna** | R, G, B (RGB); Y, Cb, Cr (YCbCr) — total 6 kanal |
| **Jenis serangan** | Gaussian Noise, Salt & Pepper Noise, JPEG Compression, Median Filtering |
| **Variasi parameter** | 2 variasi per jenis serangan |
| **Metrik evaluasi** | PSNR, SSIM (imperceptibility); NCC (Pearson), BER (robustness) |
| **Jumlah pengulangan** | 1 kali per kombinasi (dengan seed deterministik untuk serangan stokastik) |
| **Jenis JPEG** | Kompresi per kanal grayscale (mode "L"), bukan JPEG RGB dengan chroma subsampling |
| **Generalisasi** | Hasil tidak dapat digeneralisasi ke citra/watermark lain tanpa pengujian tambahan |

---

## 6. Dasar Teori

### 6.1 Digital Image Watermarking

**Definisi:** Digital image watermarking adalah proses penyematan informasi (watermark) ke dalam citra digital sehingga (1) keberadaan watermark tidak terdeteksi secara visual (*imperceptible*), dan (2) watermark dapat diekstraksi kembali bahkan setelah citra mengalami berbagai manipulasi (*robust*).

**Klasifikasi berdasarkan kebutuhan saat ekstraksi:**
- **Non-blind (informed) watermarking:** Membutuhkan citra host asli saat ekstraksi.
- **Semi-blind watermarking:** Membutuhkan watermark asli saat ekstraksi.
- **Blind watermarking:** Tidak membutuhkan citra host asli maupun watermark asli saat ekstraksi — hanya membutuhkan parameter (kunci rahasia dan nilai Δ).

Penelitian ini menggunakan **blind watermarking**, yang diimplementasikan melalui QIM extraction tanpa referensi host.

**Karakteristik yang dikompromikan:**
- **Imperceptibility:** Perubahan piksel harus tidak terdeteksi mata manusia. Diukur dengan PSNR dan SSIM.
- **Robustness:** Watermark harus dapat diekstraksi setelah manipulasi citra. Diukur dengan NCC dan BER.
- **Kapasitas:** Jumlah bit yang dapat disisipkan. Dalam penelitian ini: 1024 bit (32×32).
- **Security:** Tidak diuji secara eksplisit dalam penelitian ini.

### 6.2 Discrete Wavelet Transform (DWT)

**Pengertian:** DWT adalah transformasi sinyal yang mendekomposisi sinyal (atau citra) ke dalam representasi multi-resolusi menggunakan fungsi wavelet yang berskala dan bergeser.

**Cara kerja pada citra 2D:** Untuk citra 2D, DWT diterapkan secara terpisah pada baris kemudian kolom (atau sebaliknya). Satu level DWT menghasilkan empat subband:
- **LL (*Low-Low*):** Aproksimasi kasar — memuat sebagian besar energi dan informasi spasial, mirip thumbnail versi kecil citra.
- **LH (*Low-High*):** Detail horizontal — menangkap tepi dan tekstur horizontal.
- **HL (*High-Low*):** Detail vertikal — menangkap tepi dan tekstur vertikal.
- **HH (*High-High*):** Detail diagonal — menangkap tepi diagonal dan noise.

**Haar Wavelet:** Wavelet paling sederhana — fungsi scaling dan wavelet berbentuk persegi. Haar digunakan dalam penelitian ini karena:
- Implementasi sederhana dan efisien.
- Lossless pada bilangan integer (dengan modifikasi).
- Mudah diinverskan secara sempurna.

**Level dekomposisi:** Penelitian ini menggunakan level 1 (`level=1`, `mode='periodization'`). Citra host 512×512 menghasilkan subband LL berukuran 256×256 piksel.

**Boundary mode:** `periodization` — citra diperlakukan seolah-olah bersifat periodik di batas. Ini memastikan ukuran subband persis setengah dari ukuran input, tanpa padding tambahan.

**Relevansi dalam watermarking:** Subband LL dipilih sebagai lokasi embedding karena memiliki energi tertinggi dan lebih tahan terhadap manipulasi citra dibanding subband detail (LH, HL, HH).

### 6.3 Discrete Cosine Transform (DCT)

**Pengertian:** DCT adalah transformasi yang memetakan sinyal dari domain ruang/waktu ke domain frekuensi menggunakan fungsi kosinus. DCT tipe II (paling umum) digunakan dalam standar kompresi seperti JPEG.

**Cara kerja pada blok 8×8:** Setiap blok piksel 8×8 ditransformasikan ke 64 koefisien frekuensi:

$$F(u, v) = \alpha(u)\,\alpha(v) \sum_{x=0}^{7} \sum_{y=0}^{7} f(x, y) \cos\!\left[\frac{(2x+1)u\pi}{16}\right] \cos\!\left[\frac{(2y+1)v\pi}{16}\right]$$

di mana $\alpha(0) = \frac{1}{\sqrt{8}}$ dan $\alpha(u) = \frac{1}{2}$ untuk $u > 0$.

**Distribusi koefisien:**
- $F(0,0)$ — DC coefficient: komponen rata-rata blok (nilai tertinggi).
- Koefisien rendah $(u, v)$ kecil — frekuensi rendah: pola berubah lambat.
- Koefisien tinggi $(u, v)$ besar — frekuensi tinggi: detail dan noise.

**Posisi koefisien yang digunakan:** $(u=2, v=3)$ — termasuk koefisien frekuensi **menengah**. Alasan:
- Koefisien DC terlalu dominan secara perseptual, modifikasi menyebabkan artefak blok yang terlihat jelas.
- Koefisien frekuensi tinggi rentan hilang saat JPEG compression atau median filtering.
- Koefisien frekuensi menengah memberikan kompromi: cukup tahan terhadap serangan, cukup tidak sensitif secara perseptual.

### 6.4 Quantization Index Modulation (QIM)

**Pengertian:** QIM adalah teknik embedding yang memetakan informasi bit ke dalam *quantization index* dari suatu nilai host. Dikembangkan oleh Chen dan Wornell (2001), QIM memanfaatkan dua set kuantisasi (codebook) berbeda untuk mewakili bit 0 dan bit 1.

**Prinsip kuantisasi:** Nilai host $x$ (koefisien DCT) dimodifikasi menjadi $\hat{x}$ menggunakan kuantisasi yang bergantung pada bit watermark $b \in \{0, 1\}$.

**Rumus embedding (Uniform Scalar QIM, implementasi aktual dari `qim_embedding.py`):**

$$\hat{x} = \Delta \cdot \left\lfloor \frac{x}{\Delta} + 0.5 - \frac{b}{2} \right\rfloor + b \cdot \frac{\Delta}{2}$$

Ekuivalen:
- Untuk $b = 0$: $\hat{x} = \Delta \cdot \text{round}\!\left(\frac{x}{\Delta}\right)$ → kuantisasi ke kelipatan genap $\Delta$
- Untuk $b = 1$: $\hat{x} = \Delta \cdot \text{round}\!\left(\frac{x}{\Delta} - 0.5\right) + \frac{\Delta}{2}$ → kuantisasi ke kelipatan ganjil $\frac{\Delta}{2}$

**Rumus extraction blind (implementasi aktual dari `qim_extraction.py`):**

$$\hat{b} = \text{round}\!\left(\frac{y}{\Delta/2}\right) \bmod 2$$

di mana $y$ adalah koefisien DCT dari citra ter-watermark (atau citra setelah serangan).

**Parameter Delta (Δ):** Nilai $\Delta$ menentukan jarak antara dua codebook:
- **Δ besar → robustness tinggi, imperceptibility rendah** (distorsi lebih besar karena koefisien digeser lebih jauh).
- **Δ kecil → imperceptibility tinggi, robustness rendah** (koefisien hanya digeser sedikit, mudah dirusak oleh noise).
- **Implementasi final:** $\Delta = 60.0$ (dari `config.py` dan terverifikasi dari data CSV yang menampilkan `qim_delta=60.0`).

**Properti penting:** Extraction bersifat **blind** — tidak membutuhkan citra host asli, hanya membutuhkan parameter $\Delta$ yang sama dengan saat embedding.

### 6.5 Ruang Warna RGB dan YCbCr

**RGB (Red, Green, Blue):**
- Setiap piksel diwakili oleh tiga komponen: intensitas merah ($R$), hijau ($G$), dan biru ($B$).
- Rentang: $[0, 255]$ untuk uint8.
- Additive color model — tiga kanal berkontribusi sama dalam persepsi warna.
- Komputer dan kamera pada umumnya menggunakan representasi RGB secara internal.

**YCbCr (Luminance-Chrominance):**
- Memisahkan informasi kecerahan ($Y$, luminance) dari informasi warna ($Cb$, $Cr$, chrominance).
- $Y$: komponen luminansi — mengandung sebagian besar detail perseptual visual manusia.
- $Cb$: chrominance-blue — perbedaan warna biru terhadap luminansi.
- $Cr$: chrominance-red — perbedaan warna merah terhadap luminansi.

**Konversi RGB ke YCbCr (implementasi aktual dari `color_conversion.py`, formula ITU-R BT.601):**

$$\begin{bmatrix} Y \\ Cb \\ Cr \end{bmatrix} = \begin{bmatrix} 0.299 & 0.587 & 0.114 \\ -0.168736 & -0.331264 & 0.5 \\ 0.5 & -0.418688 & -0.081312 \end{bmatrix} \begin{bmatrix} R \\ G \\ B \end{bmatrix} + \begin{bmatrix} 0 \\ 128 \\ 128 \end{bmatrix}$$

**Karakteristik kanal yang relevan untuk watermarking:**
- Kanal Y: sangat sensitif secara perseptual (HVS — Human Visual System peka terhadap luminansi). Modifikasi Y lebih mudah terdeteksi.
- Kanal Cb dan Cr: kurang sensitif secara perseptual. Embedding mungkin kurang terlihat tetapi karakteristik kompresi berbeda.
- Kanal Cb/Cr biasanya di-downsample lebih agresif pada kompresi JPEG standar (chroma subsampling 4:2:0 atau 4:2:2).

**Alasan membandingkan enam kanal:** Untuk memahami secara empiris bagaimana perbedaan karakteristik kanal (luminansi vs. krominans, RGB vs. YCbCr) mempengaruhi kinerja watermarking pada kondisi embedding yang identik (Δ sama, blok yang sama).

### 6.6 Serangan pada Citra Digital

Keempat serangan berikut diimplementasikan dalam `attack_simulation.py` dan terverifikasi dari data eksperimen.

**A. Gaussian Noise**

*Prinsip:* Noise acak berdistribusi Gaussian (kurva lonceng) ditambahkan ke setiap piksel. Noise ini memodelkan gangguan elektronik pada sensor kamera atau transmisi sinyal.

*Implementasi (dari kode aktual):*
- Parameter `variance` dinyatakan dalam skala $[0, 1]$.
- Konversi: $\sigma_{255} = \sqrt{\text{variance}} \times 255$
- Variance 0.001 → $\sigma_{255} \approx 8.06$; Variance 0.005 → $\sigma_{255} \approx 18.03$
- Seed deterministik untuk reproducibility.

*Dampak:* Memodifikasi setiap koefisien DCT yang telah mengandung watermark secara acak, berpotensi membalik bit watermark yang berdekatan dengan batas kuantisasi.

*Variasi parameter yang diuji:* `variance` ∈ {0.001, 0.005}

**B. Salt and Pepper Noise**

*Prinsip:* Sebagian piksel dipilih secara acak dan diganti dengan nilai ekstrem: 255 (salt/putih) atau 0 (pepper/hitam). Memodelkan kerusakan sensor (dead pixel, hot pixel) atau kesalahan transmisi digital.

*Implementasi (dari kode aktual):*
- `amount` = proporsi piksel yang terkena noise.
- Jumlah piksel tepat: $n = \text{round}(\text{amount} \times \text{jumlah\_piksel})$
- 50% dari piksel terkena menjadi 255 (salt), 50% menjadi 0 (pepper).
- Seed deterministik untuk reproducibility.

*Dampak:* Perubahan drastis pada nilai piksel tertentu dapat menyebabkan bit watermark pada posisi tersebut gagal diekstraksi.

*Variasi parameter yang diuji:* `amount` ∈ {0.01, 0.03}

**C. JPEG Compression**

*Prinsip:* Kompresi JPEG adalah kompresi *lossy* yang membuang informasi frekuensi tinggi untuk mengurangi ukuran file. Proses JPEG melibatkan DCT blok 8×8, kuantisasi koefisien, dan enkoding Huffman. Karena watermark disisipkan di koefisien frekuensi menengah, kompresi JPEG dapat memodifikasi nilai koefisien tersebut.

*Implementasi (dari kode aktual, `jpeg_compression()` di `attack_simulation.py`):*
- Channel diperlakukan sebagai citra **grayscale** (mode `"L"` di Pillow).
- **Tidak ada chroma subsampling** karena diproses per kanal secara terpisah.
- Proses dilakukan di memori (`io.BytesIO`), deterministik.

*⚠️ Keterbatasan penting:* Karena JPEG diterapkan per kanal grayscale, hasilnya tidak sama dengan JPEG RGB standar yang melakukan chroma subsampling pada Cb/Cr. Lihat Bagian 11 untuk analisis keterbatasan ini.

*Variasi parameter yang diuji:* `quality` ∈ {50, 20}

**D. Median Filtering**

*Prinsip:* Setiap piksel diganti dengan nilai median dari piksel-piksel di sekitarnya dalam jendela kernel $k \times k$. Filter non-linear yang efektif menghilangkan noise impulsif (salt-pepper) namun juga menghaluskan tepi. Dapat merusak watermark dengan meratakan variasi lokal yang diinduksi embedding.

*Implementasi (dari kode aktual, menggunakan OpenCV):*
- `kernel_size` harus bilangan bulat ganjil ≥ 3.
- Tepi citra ditangani dengan perluasan piksel tepi (border replication).
- Deterministik, tidak membutuhkan seed.

*Variasi parameter yang diuji:* `kernel_size` ∈ {3, 5}

### 6.7 Metrik Evaluasi

Implementasi keempat metrik berikut diverifikasi dari `evaluation.py`.

---

**A. Peak Signal-to-Noise Ratio (PSNR)**

*Definisi:* Rasio antara daya maksimum sinyal dan daya noise/distorsi. Mengukur imperceptibility secara kuantitatif.

*Rumus (implementasi aktual):*

$$\text{PSNR} = 10 \cdot \log_{10}\!\left(\frac{D^2}{\text{MSE}}\right) \quad \text{(dB)}$$

$$\text{MSE} = \frac{1}{N} \sum_{i=1}^{N} (I_i - \hat{I}_i)^2$$

**Keterangan simbol:**
- $I_i$: nilai piksel/koefisien citra asli pada posisi $i$.
- $\hat{I}_i$: nilai piksel/koefisien citra ter-watermark (atau citra setelah serangan) pada posisi $i$.
- $N$: jumlah total piksel/elemen yang dibandingkan.
- $D = 255.0$: nilai data range piksel; selalu 255 (konstan, tidak diambil dari rentang aktual).
- **PSNR = ∞** jika MSE = 0 (citra identik).

**Cara penerapan dalam penelitian:**
- `PSNR_channel`: dihitung antara **channel asli 2D** dan **channel watermarked float64** (sebelum pembulatan uint8). Ini adalah metrik utama perbandingan antar-kanal.
- `PSNR_rgb`: dihitung antara **citra RGB host asli** dan **citra RGB hasil watermarking (uint8)**. Hanya untuk baris No Attack, sebagai metrik tambahan.
- `PSNR_attack`: dihitung antara **channel watermarked uint8 (base_u8)** dan **channel setelah serangan**. Mengukur dampak serangan saja.

**Interpretasi:**
- PSNR ≥ 40 dB: imperceptibility baik (umumnya diterima dalam watermarking).
- PSNR ≥ 30 dB: masih dapat diterima secara visual untuk banyak aplikasi.
- PSNR < 20 dB: degradasi visual yang terlihat jelas.

---

**B. Structural Similarity Index Measure (SSIM)**

*Definisi:* Metrik perbandingan kualitas citra yang mempertimbangkan luminansi, kontras, dan struktur secara bersamaan, lebih sesuai dengan persepsi visual manusia daripada PSNR.

*Rumus (scikit-image, window 7×7):*

$$\text{SSIM}(x, y) = \frac{(2\mu_x\mu_y + C_1)(2\sigma_{xy} + C_2)}{(\mu_x^2 + \mu_y^2 + C_1)(\sigma_x^2 + \sigma_y^2 + C_2)}$$

**Keterangan simbol:**
- $\mu_x, \mu_y$: rata-rata lokal dari window pada citra $x$ dan $y$.
- $\sigma_x^2, \sigma_y^2$: variansi lokal.
- $\sigma_{xy}$: kovarians lokal.
- $C_1 = (k_1 D)^2$ dan $C_2 = (k_2 D)^2$: konstanta stabilisasi (default scikit-image: $k_1=0.01$, $k_2=0.03$, $D=255$).
- Nilai SSIM merupakan **rata-rata peta SSIM** dari seluruh window.

**Cara penerapan:** Identik dengan PSNR — tiga pasangan pembanding yang sama (`SSIM_channel`, `SSIM_rgb`, `SSIM_attack`).

**Interpretasi:**
- SSIM = 1.0: citra identik.
- SSIM > 0.95: imperceptibility sangat baik.
- SSIM > 0.80: masih dapat diterima secara visual.
- SSIM < 0.70: degradasi visual signifikan.

---

**C. Normalized Cross-Correlation (NCC)**

*Definisi:* Mengukur kemiripan pola antara watermark asli $W$ dan watermark yang diekstraksi $W^*$. Penelitian ini menggunakan **NCC zero-mean (korelasi Pearson)** untuk menghindari bias pada watermark biner yang tidak seimbang (proporsi bit 0 ≠ bit 1).

*Rumus (implementasi aktual dari `evaluation.py`):*

$$\text{NCC} = \frac{\sum_{i} (W_i - \bar{W})(W_i^* - \bar{W}^*)}{\sqrt{\sum_{i}(W_i - \bar{W})^2 \cdot \sum_{i}(W_i^* - \bar{W}^*)^2}}$$

**Keterangan simbol:**
- $W_i$: nilai bit watermark asli ke-$i$ (nilai ∈ {0, 1}).
- $W_i^*$: nilai bit watermark yang diekstraksi ke-$i$.
- $\bar{W}$: rata-rata watermark asli.
- $\bar{W}^*$: rata-rata watermark yang diekstraksi.
- Nilai ∈ $[-1, 1]$.

**Interpretasi:**
- NCC = 1.0: watermark identik — ekstraksi sempurna.
- NCC ≈ 0: tidak ada korelasi — ekstraksi mendekati acak (setara noise).
- NCC = −1.0: watermark terbalik total.
- NCC = NaN: salah satu array konstan (tidak terdefinisi secara matematis).

---

**D. Bit Error Rate (BER)**

*Definisi:* Proporsi bit watermark yang gagal diekstraksi dengan benar.

*Rumus (implementasi aktual dari `evaluation.py`):*

$$\text{BER} = \frac{1}{N} \sum_{i=1}^{N} |W_i \oplus W_i^*|$$

atau secara setara: $\text{BER} = \frac{\text{jumlah bit yang berbeda}}{N}$

**Keterangan simbol:**
- $W_i \in \{0, 1\}$: bit watermark asli.
- $W_i^* \in \{0, 1\}$: bit watermark yang diekstraksi.
- $N = 32 \times 32 = 1024$: total bit watermark.
- $\oplus$: operasi XOR.

**Penting:** BER dalam `evaluation.py` **tidak melakukan thresholding ulang** — input harus sudah biner {0, 1}. Jika ukuran tidak sama, akan terjadi ValueError (tidak dipotong diam-diam).

**Interpretasi:**
- BER = 0.0: seluruh bit benar — ekstraksi sempurna.
- BER ≈ 0.5: mendekati tebakan acak — watermark tidak dapat dipulihkan.
- BER = 1.0: semua bit terbalik.

---

## 7. Metodologi Penelitian

### 7.1 Diagram Alur Penelitian End-to-End

```mermaid
flowchart TD
    A["Dataset: 4.2.03.png (512×512 RGB)"] --> B[Preprocessing Host]
    C["Dataset: logo.png"] --> D[Preprocessing Watermark]
    B --> E[Ekstraksi 6 Kanal Warna]
    D --> F["Watermark Biner 32×32 (Otsu)"]
    E --> G[Loop setiap Kanal]
    F --> G
    G --> H[Haar DWT Level 1]
    H --> I["Subband LL (256×256)"]
    I --> J["DCT Blok 8×8 → 1024 blok"]
    J --> K["Pilih Koefisien posisi (2,3) raster order → (32,32)"]
    K --> L["QIM Embedding (Δ=60.0)"]
    F --> L
    L --> M["IDCT + IDWT → Channel Watermarked (float64)"]
    M --> N["Konversi uint8 (clip + round)"]
    N --> O{Kondisi?}
    O -->|No Attack| P[Evaluasi Imperceptibility]
    O -->|With Attack| Q[Simulasi Serangan]
    P --> R["PSNR_channel, SSIM_channel, PSNR_rgb, SSIM_rgb"]
    P --> S["Blind Extraction → NCC, BER"]
    Q --> T["Gaussian/S&P/JPEG/Median"]
    T --> U["Blind Extraction dari channel terserang"]
    U --> V["NCC, BER, PSNR_attack, SSIM_attack"]
    R --> W[Report Generator]
    S --> W
    V --> W
    W --> X["CSV, Grafik, HTML Viewer"]
```

### 7.2 Penjelasan Naratif Tahap demi Tahap

**Tahap 1 — Pemuatan Citra:**
- Host: `4.2.03.png` dimuat dari `dataset/host/` sebagai RGB uint8 (H=512, W=512, 3 kanal).
- Watermark: `logo.png` dimuat dari `dataset/watermark/`.

**Tahap 2 — Preprocessing Watermark:**
Pipeline `preprocess_watermark()` dari `preprocessing.py`:
1. Konversi ke grayscale (BT.601: 0.299R + 0.587G + 0.114B).
2. Padding ke bujur sangkar dengan nilai 255 (putih) untuk mempertahankan aspect ratio (`WATERMARK_KEEP_ASPECT = True`).
3. Resize ke 32×32 menggunakan interpolasi `INTER_AREA`.
4. Binarisasi dengan Otsu thresholding: putih → 1, hitam → 0.
5. Validasi output: shape (32, 32), dtype uint8, nilai hanya {0, 1}.

**Tahap 3 — Konversi Ruang Warna:**
- RGB channels (R, G, B): dipisahkan langsung dari citra host uint8.
- YCbCr channels (Y, Cb, Cr): dikonversi menggunakan ITU-R BT.601, disimpan sebagai float64 tanpa pembulatan.

**Tahap 4 — Dekomposisi DWT:**
- `apply_haar_dwt(channel_f64, level=1, wavelet='haar', mode='periodization')`
- Input: kanal 2D float64 (512×512).
- Output: (LL, LH, HL, HH), masing-masing berukuran 256×256.
- Hanya LL yang digunakan untuk embedding.

**Tahap 5 — DCT Blok 8×8 pada LL:**
- `apply_dct_blocks(ll, block_size=8)`
- Subband LL 256×256 dibagi menjadi blok 8×8: 32×32 = 1024 blok.
- Setiap blok ditransformasi dengan DCT 2D tipe II ortonormal.

**Tahap 6 — Pemilihan Koefisien:**
- Dari setiap blok DCT, diambil koefisien pada posisi `(2, 3)` (row=2, col=3 dalam blok 8×8).
- 1024 koefisien diambil dalam raster order (kiri-ke-kanan, atas-ke-bawah) dan direshape menjadi (32, 32).

**Tahap 7 — QIM Embedding:**
- `embed_watermark_qim(selected_coefficients, watermark_binary, delta=60.0)`
- Setiap bit watermark $b$ disisipkan ke koefisien DCT yang bersesuaian menggunakan rumus QIM.
- Output: `modified_coefficients` (32, 32) float64.

**Tahap 8 — Rekonstruksi Citra:**
- Koefisien yang telah dimodifikasi dikembalikan ke blok masing-masing.
- Inverse DCT diterapkan pada setiap blok → LL_modified.
- Inverse DWT menggunakan LL_modified dan LH, HL, HH asli yang tidak berubah → kanal watermarked float64.
- Pembulatan dan clipping: `base_u8 = clip(round(channel_watermarked), 0, 255).astype(uint8)`

**Tahap 9 — Simulasi Serangan:**
- Serangan diterapkan pada `base_u8` (salinan, bukan `base_u8` sendiri).
- Urutan serangan per kanal: No Attack → Gaussian (2 var) → Salt&Pepper (2 amount) → JPEG (2 quality) → Median (2 kernel_size).

**Tahap 10 — Blind Extraction:**
- Dari channel yang telah diserang (uint8): DWT → DCT → ambil koefisien (2,3) raster order → QIM extraction.
- `extract_watermark_qim(extracted_coefficients, watermark_shape=(32,32), delta=60.0)`
- Output: `watermark_recovered` (32, 32) uint8 {0, 1}.

**Tahap 11 — Perhitungan Metrik:**
- No Attack: PSNR_channel, SSIM_channel (channel asli vs. channel watermarked float64), PSNR_rgb, SSIM_rgb, NCC, BER.
- With Attack: NCC, BER (watermark asli vs. watermark recovered), PSNR_attack, SSIM_attack (base_u8 vs. channel attacked).

**Tahap 12 — Penyimpanan Hasil:**
- Setiap baris eksperimen disimpan ke `checkpoint.jsonl` secara streaming.
- Setelah semua selesai: ekspor ke `experiment_results.csv`, ringkasan CSV, dan laporan teks.

---

## 8. Detail Implementasi Algoritma

### 8.1 Data Input

| Properti | Nilai Aktual |
|---|---|
| Citra host | `dataset/host/4.2.03.png` |
| Dimensi host | 512×512 piksel, 3 kanal |
| Format host | PNG, dimuat sebagai RGB uint8 [0, 255] |
| Citra watermark | `dataset/watermark/logo.png` |
| Ukuran watermark (input) | Variabel — logo asli multi-resolusi |
| Ukuran watermark (setelah preprocessing) | 32×32 piksel, biner {0, 1} |
| Penanganan alpha channel | Tidak disebutkan secara eksplisit dalam `preprocessing.py` untuk host; watermark dikonversi ke grayscale (alpha diabaikan oleh `cv2.cvtColor`) |

### 8.2 Preprocessing

**Preprocessing Host (`preprocess_host()`):**
- Validasi: harus np.ndarray, shape (H, W, 3), dtype uint8.
- Tidak ada resize, tidak ada normalisasi.
- Mengembalikan salinan RGB uint8 ukuran asli.

**Preprocessing Watermark (`preprocess_watermark()`):**

```
Input RGB/gray → to_grayscale() → pad_to_square(pad=255) → resize_watermark(32×32, INTER_AREA) → binarize_watermark(Otsu) → validate_binary_watermark()
```

Langkah padding:
- Hitung sisi bujur sangkar = max(H, W).
- Tambahkan padding simetris (atas-bawah, kiri-kanan) dengan nilai 255 (putih).
- Hal ini memastikan logo tidak terdistorsi saat di-resize ke 32×32.

Binarisasi Otsu:
- Metode adaptif yang menentukan threshold secara otomatis berdasarkan histogram citra.
- Piksel > threshold → terang → nilai 1 (putih).
- Piksel ≤ threshold → gelap → nilai 0 (hitam).

### 8.3 Embedding Hybrid DWT-DCT-QIM

Alur lengkap dalam satu panggilan kombinasi:

```
prepare_embedding_coefficients(channel)
  → apply_haar_dwt(channel_f64, level=1, wavelet='haar', mode='periodization')
       → subband LL (256×256), LH, HL, HH tersimpan di context
  → apply_dct_blocks(ll, block_size=8)
       → 32×32 grid blok DCT 8×8
  → get_selected_coefficients(dct_blocks, position=(2,3))
       → grid 32×32 koefisien
  → ambil 1024 pertama (raster order) → reshape (32,32)
  → return selected_coefficients (32,32), transform_context

embed_watermark_qim(selected_coefficients, watermark_binary, delta=60.0)
  → modified_coefficients = Δ·floor(x/Δ + 0.5 - b/2) + b·(Δ/2)
  → return modified_coefficients (32,32)

reconstruct_from_embedding_coefficients(transform_context, modified_coefficients)
  → replace_selected_coefficients(dct_blocks, modified_coefficients, block_indices, position=(2,3))
  → inverse_dct_blocks(new_dct_blocks) → LL_modified
  → inverse_haar_dwt((LL_modified, LH, HL, HH), original_shape, wavelet='haar', mode='periodization')
  → return channel_reconstructed (float64)

base_u8 = np.clip(np.rint(channel_reconstructed), 0, 255).astype(np.uint8)
```

**Catatan penting:** Subband LH, HL, HH tidak dimodifikasi — hanya subband LL yang mengandung watermark.

### 8.4 Extraction (Blind)

```
extract_dct_coefficients(channel_attacked_or_watermarked)
  → apply_haar_dwt(channel_f64, level=1, wavelet='haar', mode='periodization')
  → apply_dct_blocks(ll_w, block_size=8)
  → ambil 1024 koefisien raster order → reshape (32,32)
  → return extracted_coefficients (32,32)

extract_watermark_qim(extracted_coefficients, watermark_shape=(32,32), delta=60.0)
  → half_delta = 60.0 / 2.0 = 30.0
  → quantized_index = round(y / half_delta).astype(int64)
  → bits_flat = (quantized_index % 2).astype(uint8)
  → watermark_recovered = bits_flat.reshape(32, 32)
  → return watermark_recovered (32,32) uint8 {0,1}
```

### 8.5 Parameter Algoritma

| Parameter | Nilai Aktual | Fungsi | Pengaruh terhadap Proses |
|---|---|---|---|
| Wavelet | `haar` | Jenis wavelet DWT | Menentukan filter analisis/sintesis yang digunakan |
| Level DWT | `1` | Kedalaman dekomposisi | Level 1 → LL berukuran H/2 × W/2 = 256×256 |
| Boundary mode DWT | `periodization` | Penanganan batas citra | Ukuran subband persis setengah dari input |
| Ukuran blok DCT | `8×8` | Granularitas analisis frekuensi | 1024 blok dari LL 256×256 |
| Posisi koefisien DCT | `(2, 3)` | Koefisien yang diembedding | Frekuensi menengah — kompromi robustness vs. imperceptibility |
| Delta QIM (Δ) | `60.0` | Langkah kuantisasi | Distorsi per koefisien ≈ Δ/4 rata-rata; makin besar → makin robust |
| Ukuran watermark | `32×32 = 1024 bit` | Kapasitas embedding | 1 bit per blok DCT; seluruh 1024 blok digunakan |
| Metode binarisasi | Otsu | Thresholding watermark | Adaptif terhadap konten logo |
| Interpolasi resize | `INTER_AREA` | Resize watermark | Anti-aliasing, cocok untuk downscaling |
| Pad watermark | `True`, putih (255) | Pertahankan aspect ratio logo | Mencegah distorsi bentuk watermark |

---

## 9. Skenario Eksperimen

### 9.1 Konfigurasi Eksperimen

| Komponen | Nilai |
|---|---|
| Host image | `4.2.03.png` |
| Watermark image | `logo.png` |
| Jumlah kanal | 6 (R, G, B, Y, Cb, Cr) |
| Jumlah jenis serangan | 4 (Gaussian, S&P, JPEG, Median) |
| Variasi parameter per serangan | 2 |
| Kondisi No Attack | 1 per kanal |
| Jumlah skenario per kanal | 1 (No Attack) + 2+2+2+2 (With Attack) = 9 |
| Total skenario | 6 × 9 = **54** |
| Jumlah pengulangan | 1 (seed deterministik untuk serangan stokastik) |
| Base seed | 42 |

### 9.2 Grid Serangan (Terverifikasi dari `DEFAULT_ATTACK_GRID` di `experiment_runner.py`)

| Jenis Serangan | Parameter | Nilai 1 | Nilai 2 | Stokastik? |
|---|---|---|---|---|
| Gaussian Noise | `variance` | 0.001 | 0.005 | Ya (seed per kombinasi) |
| Salt and Pepper | `amount` | 0.01 | 0.03 | Ya (seed per kombinasi) |
| JPEG Compression | `quality` | 50 | 20 | Tidak (deterministik) |
| Median Filtering | `kernel_size` | 3 | 5 | Tidak (deterministik) |

### 9.3 Perhitungan Total Skenario

```
No Attack:          6 kanal × 1 = 6
Gaussian Noise:     6 kanal × 2 variasi × 1 ulangan = 12
Salt & Pepper:      6 kanal × 2 variasi × 1 ulangan = 12
JPEG Compression:   6 kanal × 2 variasi × 1 ulangan = 12
Median Filtering:   6 kanal × 2 variasi × 1 ulangan = 12
                                            TOTAL = 54 skenario
```

Verifikasi: file `experiment_results.csv` memiliki **55 baris** (1 baris header + 54 baris data). ✅

### 9.4 Mekanisme Seed Deterministik

Seed untuk setiap serangan stokastik diturunkan dari empat elemen:
```python
key = [base_seed, crc32(attack_name), crc32(format(parameter, "g")), repeat_index]
seed = np.random.SeedSequence(key).generate_state(1)[0]
```
Seed ini **sama untuk semua kanal** (R, G, B, Y, Cb, Cr) pada kombinasi serangan yang sama, sehingga perbandingan antar-kanal bersifat berpasangan (*paired comparison*).

---

## 10. Hasil Eksperimen

> **Sumber data:** `outputnew/metrics/experiment_results.csv` dan `outputnew/metrics/summary_no_attack.csv`  
> **Semua angka diverifikasi langsung dari file CSV.**

### 10.1 Hasil No Attack (Imperceptibility)

| Ruang Warna | Kanal | PSNR_channel (dB) | SSIM_channel | PSNR_rgb (dB) | SSIM_rgb | NCC | BER |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| RGB | R | 47.5554 | 0.9972 | 52.0320 | 0.9990 | 1.0000 | 0.0000 |
| RGB | G | 47.6140 | 0.9979 | 52.1347 | 0.9993 | 1.0000 | 0.0000 |
| RGB | B | 47.5676 | 0.9978 | 52.0217 | 0.9992 | 1.0000 | 0.0000 |
| YCbCr | Y | **47.6831** | 0.9976 | 47.3572 | 0.9976 | 1.0000 | 0.0000 |
| YCbCr | Cb | 46.6817 | 0.9924 | 46.2644 | 0.9975 | 1.0000 | 0.0000 |
| YCbCr | Cr | 46.3379 | **0.9906** | 46.9702 | 0.9972 | 1.0000 | 0.0000 |

**Temuan:**
- PSNR tertinggi: Kanal Y (47.68 dB). PSNR terendah: Kanal Cr (46.34 dB). Rentang: 1.35 dB.
- SSIM tertinggi: Kanal G (0.9979). SSIM terendah: Kanal Cr (0.9906). Rentang: 0.0073.
- Semua kanal: NCC = 1.0, BER = 0.0 → embedding dan extraction berfungsi sempurna.
- Semua nilai PSNR > 40 dB dan SSIM > 0.99 → imperceptibility baik pada seluruh kanal.

### 10.2 Hasil With Attack — Robustness

#### 10.2.1 Gaussian Noise

| Kanal | NCC (var=0.001) | NCC (var=0.005) | BER (var=0.001) | BER (var=0.005) |
|:---:|:---:|:---:|:---:|:---:|
| R | 0.8510 | 0.2248 | 0.0693 | 0.3838 |
| G | 0.8316 | 0.2094 | 0.0781 | 0.3896 |
| B | 0.8255 | 0.2266 | 0.0811 | 0.3848 |
| Y | 0.8436 | 0.2060 | 0.0723 | 0.3926 |
| Cb | 0.8374 | 0.2011 | 0.0752 | 0.3965 |
| Cr | 0.8394 | 0.2248 | 0.0742 | 0.3838 |

#### 10.2.2 Salt and Pepper Noise

| Kanal | NCC (amt=0.01) | NCC (amt=0.03) | BER (amt=0.01) | BER (amt=0.03) |
|:---:|:---:|:---:|:---:|:---:|
| R | 0.4994 | 0.0608 | 0.2422 | 0.4746 |
| G | 0.4985 | 0.0256 | 0.2422 | 0.4912 |
| B | 0.4665 | 0.0470 | 0.2578 | 0.4785 |
| Y | 0.5092 | 0.0329 | 0.2373 | 0.4834 |
| Cb | 0.5167 | 0.0768 | 0.2354 | 0.4609 |
| Cr | **0.5318** | **0.1052** | **0.2305** | **0.4443** |

#### 10.2.3 JPEG Compression

| Kanal | NCC (Q=50) | NCC (Q=20) | BER (Q=50) | BER (Q=20) |
|:---:|:---:|:---:|:---:|:---:|
| R | **1.0000** | 0.8012 | **0.0000** | 0.0947 |
| G | **1.0000** | 0.7992 | **0.0000** | 0.0947 |
| B | **1.0000** | 0.8120 | **0.0000** | 0.0898 |
| Y | **1.0000** | 0.7983 | **0.0000** | 0.0947 |
| Cb | **1.0000** | 0.8818 | **0.0000** | 0.0547 |
| Cr | **1.0000** | **0.9146** | **0.0000** | **0.0410** |

#### 10.2.4 Median Filtering

| Kanal | NCC (k=3) | NCC (k=5) | BER (k=3) | BER (k=5) |
|:---:|:---:|:---:|:---:|:---:|
| R | 0.3879 | 0.0375 | 0.2988 | 0.4785 |
| G | 0.5399 | 0.0439 | 0.2217 | 0.4746 |
| B | 0.5156 | 0.0441 | 0.2314 | 0.4873 |
| Y | 0.4571 | 0.0462 | 0.2617 | 0.4805 |
| Cb | **0.8768** | 0.0957 | **0.0576** | 0.4258 |
| Cr | 0.8576 | 0.2391 | 0.0703 | **0.4961** |

### 10.3 Ringkasan Agregat Performa per Kanal

| Kanal | PSNR_ch (dB) | SSIM_ch | NCC (G 0.001) | NCC (G 0.005) | NCC (SP 0.01) | NCC (SP 0.03) | NCC (JPEG 50) | NCC (JPEG 20) | NCC (Med 3) | NCC (Med 5) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| R | 47.56 | 0.9972 | 0.851 | 0.225 | 0.499 | 0.061 | 1.000 | 0.801 | 0.388 | 0.038 |
| G | 47.61 | 0.9979 | 0.832 | 0.209 | 0.499 | 0.026 | 1.000 | 0.799 | 0.540 | 0.044 |
| B | 47.57 | 0.9978 | 0.826 | 0.227 | 0.467 | 0.047 | 1.000 | 0.812 | 0.516 | 0.044 |
| Y | 47.68 | 0.9976 | 0.844 | 0.206 | 0.509 | 0.033 | 1.000 | 0.798 | 0.457 | 0.046 |
| Cb | 46.68 | 0.9924 | 0.837 | 0.201 | 0.517 | 0.077 | 1.000 | 0.882 | **0.877** | 0.096 |
| Cr | 46.34 | 0.9906 | 0.839 | 0.225 | **0.532** | **0.105** | 1.000 | **0.915** | 0.858 | **0.239** |

---

## 11. Analisis dan Pembahasan

### 11.1 Performa No Attack — Verifikasi Embedding

Semua enam kanal menghasilkan NCC = 1.0 dan BER = 0.0 pada kondisi no attack. Ini membuktikan bahwa:
1. Pipeline embedding (DWT → DCT → QIM) berfungsi dengan benar.
2. Pipeline extraction (DWT → DCT → QIM blind) berfungsi dengan benar.
3. Konversi float64 ke uint8 dan kembali ke float64 tidak mengakibatkan kesalahan bit (karena Δ=60 cukup besar sehingga error pembulatan ±0.5 unit tidak membalik keputusan kuantisasi).

### 11.2 Kualitas Citra Setelah Embedding

PSNR_channel berkisar 46.34–47.68 dB, jauh melampaui ambang umum kelayakan watermarking (≥ 40 dB). SSIM berkisar 0.9906–0.9979, menunjukkan preservasi struktur citra yang sangat baik.

Kanal Cb dan Cr menunjukkan PSNR sedikit lebih rendah (~46.3–46.7 dB vs. 47.5–47.7 dB untuk R/G/B/Y). Hal ini wajar karena komponen krominans memiliki rentang nilai dan distribusi intensitas yang berbeda dari luminansi, sehingga embedding dengan Δ=60 memberikan distorsi relatif yang sedikit lebih besar secara per-piksel.

### 11.3 Ketahanan terhadap Gaussian Noise

Semua kanal menunjukkan performa yang sangat serupa pada kedua variasi variance:
- Variance 0.001: NCC ~ 0.826–0.851, BER ~ 0.069–0.081.
- Variance 0.005: NCC ~ 0.201–0.227, BER ~ 0.384–0.397.

Pada variance 0.005, watermark hampir tidak dapat dipulihkan (NCC mendekati 0, BER mendekati 0.5). **Tidak ada kanal yang secara konsisten unggul** untuk serangan Gaussian — perbedaan antar-kanal sangat kecil dan berada dalam batas variasi sampling.

### 11.4 Ketahanan terhadap Salt and Pepper Noise

Pada amount=0.01: semua kanal NCC ~ 0.467–0.532 — ketahanan sedang.
Pada amount=0.03: semua kanal mengalami degradasi parah (NCC ~ 0.026–0.105).

Kanal Cr menunjukkan NCC sedikit lebih baik pada kedua variasi (0.5318 dan 0.1052). Namun, selisih yang kecil (terutama pada n=1 tanpa replikasi statistik) tidak dapat disimpulkan sebagai perbedaan yang bermakna.

### 11.5 Ketahanan terhadap JPEG Compression

Ini adalah temuan paling signifikan dari penelitian:
- **Quality 50:** Semua kanal menghasilkan NCC = 1.0 dan BER = 0.0 — ekstraksi sempurna.
- **Quality 20:** Kanal Cr menunjukkan NCC = 0.9146 (BER = 0.041), Cb = 0.8818 (BER = 0.055), sementara R/G/B/Y berkisar NCC ~ 0.798–0.812 (BER ~ 0.089–0.095).

Ini menunjukkan bahwa kanal krominans **jauh lebih tahan terhadap JPEG** dibanding kanal lainnya pada kualitas rendah.

**⚠️ Keterbatasan Interpretasi:** Karena JPEG diterapkan per kanal grayscale (mode "L") tanpa chroma subsampling, hasilnya tidak mencerminkan skenario JPEG RGB dunia nyata. Pada JPEG RGB sesungguhnya, kanal Cb/Cr biasanya di-downsample lebih agresif (4:2:0), yang justru akan merugikan watermark pada kanal krominans. Kesimpulan mengenai keunggulan Cb/Cr terhadap JPEG **harus dinyatakan dengan keterbatasan implementasi ini** dalam paper.

### 11.6 Ketahanan terhadap Median Filtering

- **Kernel 3×3:** Cb (NCC=0.877) dan Cr (NCC=0.858) jauh lebih baik dari R (0.388), Y (0.457), B (0.516), G (0.540).
- **Kernel 5×5:** Semua kanal mengalami degradasi berat (NCC < 0.24), dengan Cr sedikit lebih baik (NCC=0.239).

Keunggulan Cb dan Cr pada median filtering kernel 3×3 kemungkinan terkait dengan karakteristik spasial komponen krominans yang lebih *smooth*, sehingga embedding Δ=60 pada koefisien frekuensi menengah sedikit lebih tahan terhadap perataan lokal.

### 11.7 Trade-off Robustness dan Imperceptibility

| Kanal | Imperceptibility | Robustness JPEG | Robustness Median | Trade-off |
|:---:|:---:|:---:|:---:|:---:|
| R | Sangat baik | Baik | Rendah | PSNR tinggi, lemah vs. median |
| G | Sangat baik | Baik | Sedang | PSNR tertinggi di RGB |
| B | Sangat baik | Baik | Sedang | Setara G |
| Y | Terbaik (PSNR) | Baik | Sedang | PSNR tertinggi keseluruhan |
| Cb | Baik | Sangat baik | Sangat baik (k=3) | Unggul di JPEG dan Median |
| Cr | Paling rendah | Terbaik | Sangat baik | Paling robust, PSNR terkecil |

---

## 12. Keterbatasan Penelitian

1. **Jumlah citra host terbatas:** Hanya satu citra host (`4.2.03.png`). Hasil tidak dapat digeneralisasi ke jenis citra yang berbeda (citra dengan konten berbeda, tekstur berbeda, dimensi berbeda).
2. **Jumlah watermark terbatas:** Hanya satu watermark (`logo.png`). Hasil bergantung pada distribusi bit 0/1 dalam watermark biner 32×32 yang dihasilkan.
3. **Jumlah pengulangan:** Satu kali per kombinasi serangan stokastik. Untuk Gaussian dan Salt & Pepper, satu eksekusi dengan seed deterministik mungkin tidak mewakili performa rata-rata sesungguhnya.
4. **JPEG per kanal grayscale:** Tidak mencerminkan JPEG RGB standar dengan chroma subsampling. Keunggulan Cb/Cr terhadap JPEG mungkin berbeda pada skenario nyata.
5. **Skala variance Gaussian:** Variance 0.001 dan 0.005 pada skala [0, 1] adalah tingkat noise rendah-sedang. Tidak ada pengujian pada noise level yang sangat tinggi.
6. **Tidak ada uji signifikansi statistik:** Perbedaan kecil antar-kanal (< 0.05 pada NCC) tidak dapat disimpulkan sebagai perbedaan yang bermakna secara statistik.
7. **Parameter Δ tunggal:** Hanya satu nilai Δ=60.0 yang diuji secara eksperimental. Performa pada nilai Δ lain tidak dikuantifikasi (hanya disebutkan bahwa Δ=80.0 lebih robust dengan PSNR ~44.7 dB dalam komentar `config.py`).
8. **Jenis serangan terbatas:** Tidak mencakup geometric attacks (cropping, rotation, scaling), noise jenis lain (Poisson, Speckle), atau format kompresi lain (WebP, HEIC).

---

## 13. Kesimpulan

Berdasarkan hasil eksperimen pada satu citra host (4.2.03.png) dan satu watermark (logo.png) dengan 54 skenario pengujian:

1. **Embedding dan extraction berfungsi dengan benar** — semua 6 kanal menghasilkan NCC=1.0 dan BER=0.0 pada kondisi no attack, mengkonfirmasi kebenaran implementasi pipeline DWT-DCT-QIM.

2. **Imperceptibility baik pada semua kanal** — PSNR 46.34–47.68 dB, SSIM 0.9906–0.9979. Semua kanal melebihi ambang umum kelayakan watermarking (40 dB).

3. **Ketahanan terhadap JPEG compression sangat baik pada Q=50** — semua kanal sempurna. Pada Q=20, kanal Cr dan Cb menunjukkan keunggulan dibanding kanal RGB dan Y (NCC Cr=0.915 vs. R/G/B/Y ≤ 0.812).

4. **Ketahanan terhadap Median Filtering kernel 3×3** — Cb (NCC=0.877) dan Cr (NCC=0.858) jauh lebih baik dibanding R (0.388), Y (0.457), G (0.540), B (0.516). Semua kanal sangat lemah terhadap kernel 5×5.

5. **Gaussian dan Salt & Pepper:** Semua kanal menunjukkan performa setara — tidak ada kanal yang secara konsisten unggul.

6. **Trade-off terbaik secara keseluruhan:** Kanal Cr dan Cb menawarkan keseimbangan yang lebih baik antara imperceptibility yang masih baik (> 46 dB) dan robustness unggul pada JPEG dan Median Filtering.

7. **Keterbatasan interpretasi JPEG:** Karena pengujian JPEG dilakukan per kanal grayscale tanpa chroma subsampling, hasil keunggulan Cb/Cr tidak dapat langsung digeneralisasi ke JPEG RGB dunia nyata.

---

## 14. Saran Pengembangan

1. **Perluas dataset:** Gunakan lebih dari satu citra host (misalnya dari USC-SIPI atau BOWS-2) dan lebih dari satu watermark untuk mendukung generalisasi.
2. **Replikasi statistik:** Jalankan serangan stokastik dengan ≥ 5 pengulangan untuk mendapatkan estimasi performa yang lebih stabil dan dapat dilaporkan sebagai mean ± std.
3. **Uji JPEG RGB standar:** Implementasikan kompresi JPEG pada citra RGB penuh (dengan chroma subsampling) untuk mendapatkan perbandingan yang lebih realistis.
4. **Variasi parameter Δ:** Lakukan eksperimen dengan beberapa nilai Δ (misalnya 20, 40, 60, 80) untuk membuat kurva trade-off imperceptibility-robustness yang terukur.
5. **Tambahkan serangan geometri:** Cropping, rotation kecil (1-5°), dan scaling untuk menguji ketahanan terhadap manipulasi geometri.
6. **Uji signifikansi statistik:** Gunakan uji Wilcoxon atau Friedman untuk memverifikasi apakah perbedaan antar-kanal signifikan secara statistik.
7. **Eksplorasi posisi koefisien:** Bandingkan posisi koefisien DCT yang berbeda (misalnya (1,2), (3,4), (3,3)) untuk melihat apakah posisi (2,3) memang optimal.
8. **Embedding multi-bit per koefisien:** Eksplorasi QIM multi-level untuk meningkatkan kapasitas watermark tanpa memperbesar ukuran watermark biner.

---

## 15. Referensi dan Sumber Teknis

> **Penting:** Referensi di bawah ini diidentifikasi berdasarkan konten teknis proyek. **Referensi yang belum diverifikasi** ditandai dengan ⚠️. Peneliti wajib memverifikasi dan melengkapi informasi bibliografi secara mandiri.

### Referensi yang Diidentifikasi (Belum Semua Terverifikasi)

1. ⚠️ **Chen, B., & Wornell, G. W.** (2001). Quantization index modulation: A class of provably good methods for digital watermarking and information embedding. *IEEE Transactions on Information Theory*, 47(4), 1423–1443.  
   *(Referensi utama untuk QIM — perlu verifikasi DOI dan halaman)*

2. ⚠️ **Mallat, S. G.** (1989). A theory for multiresolution signal decomposition: The wavelet representation. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 11(7), 674–693.  
   *(Referensi DWT — perlu verifikasi)*

3. ⚠️ **Ahmed, N., Natarajan, T., & Rao, K. R.** (1974). Discrete cosine transform. *IEEE Transactions on Computers*, 23(1), 90–93.  
   *(Referensi DCT — perlu verifikasi)*

4. **ITU-R BT.601** — Formula konversi RGB ke YCbCr yang digunakan dalam implementasi.  
   *(Standar internasional ITU, dapat diakses di itu.int)*

5. ⚠️ **Wang, Z., Bovik, A. C., Sheikh, H. R., & Simoncelli, E. P.** (2004). Image quality assessment: From error visibility to structural similarity. *IEEE Transactions on Image Processing*, 13(4), 600–612.  
   *(Referensi SSIM)*

6. **scikit-image Contributors** — `skimage.metrics.structural_similarity()` digunakan langsung dalam `evaluation.py` dengan `data_range=255`, window 7×7.  
   *(Library yang digunakan — dapat diverifikasi dari requirements.txt)*

7. **Daubechies, I.** (1992). *Ten Lectures on Wavelets*. SIAM.  
   *(Referensi tambahan untuk DWT — ⚠️ belum diverifikasi)*

### Rumus yang Dapat Diverifikasi dari Kode

| Rumus | Sumber Kode | Status |
|---|---|---|
| QIM embedding | `qim_embedding.py`, baris 232–234 | ✅ Terverifikasi |
| QIM extraction | `qim_extraction.py`, baris 213–215 | ✅ Terverifikasi |
| PSNR | `evaluation.py`, baris 170–173 | ✅ Terverifikasi |
| SSIM | `evaluation.py`, baris 213–214 (scikit-image) | ✅ Terverifikasi |
| NCC (Pearson) | `evaluation.py`, baris 258–261 | ✅ Terverifikasi |
| BER | `evaluation.py`, baris 297–298 | ✅ Terverifikasi |
| Konversi YCbCr | `color_conversion.py` | ✅ Terverifikasi (ITU-R BT.601) |

---

## 16. Glosarium

| Istilah | Penjelasan |
|---|---|
| **BER** | Bit Error Rate — proporsi bit watermark yang gagal diekstraksi (0.0 = sempurna, ~0.5 = acak) |
| **Blind Watermarking** | Ekstraksi watermark tanpa membutuhkan citra host asli |
| **Chrominance** | Komponen warna (Cb, Cr) dalam ruang warna YCbCr, mewakili perbedaan warna |
| **DCT** | Discrete Cosine Transform — transformasi frekuensi berbasis fungsi kosinus |
| **Delta (Δ)** | Langkah kuantisasi QIM — makin besar makin robust, makin besar distorsi |
| **DWT** | Discrete Wavelet Transform — transformasi frekuensi dengan analisis multi-resolusi |
| **Haar Wavelet** | Fungsi wavelet paling sederhana — berbentuk persegi, mendukung perfect reconstruction |
| **Host Image** | Citra asli yang akan disisipkan watermark (4.2.03.png) |
| **HVS** | Human Visual System — model sistem penglihatan manusia dalam penilaian kualitas citra |
| **Imperceptibility** | Ketidakkasat-mataan watermark secara visual |
| **ITU-R BT.601** | Standar internasional konversi RGB ke YCbCr untuk video SD |
| **JPEG** | Joint Photographic Experts Group — standar kompresi citra lossy berbasis DCT |
| **Luminance** | Komponen kecerahan (Y) dalam YCbCr — paling sensitif terhadap persepsi visual manusia |
| **Median Filtering** | Penggantian piksel dengan nilai median tetangga — menghilangkan noise impulsif |
| **NCC** | Normalized Cross-Correlation (Pearson) — mengukur kemiripan pola watermark (1.0 = identik) |
| **Otsu Thresholding** | Metode binarisasi adaptif yang menentukan threshold secara otomatis dari histogram |
| **Periodization** | Mode batas DWT yang memperlakukan sinyal sebagai periodik |
| **PSNR** | Peak Signal-to-Noise Ratio — mengukur imperceptibility dalam desibel (makin tinggi makin baik) |
| **QIM** | Quantization Index Modulation — teknik embedding dengan dua codebook kuantisasi |
| **Raster Order** | Urutan pembacaan kiri-ke-kanan, atas-ke-bawah — digunakan untuk memilih blok embedding |
| **Robustness** | Kemampuan watermark bertahan setelah citra mengalami manipulasi |
| **Salt and Pepper** | Noise impulsif — piksel acak diganti 0 (pepper) atau 255 (salt) |
| **SSIM** | Structural Similarity Index Measure — mengukur imperceptibility berdasarkan persepsi visual |
| **Subband LL** | Subband aproksimasi hasil DWT — memuat energi utama dan informasi spasial kasar |
| **Uniform Scalar QIM** | Varian QIM dengan satu codebook skalar seragam — diimplementasikan dalam penelitian ini |
| **Watermark** | Informasi/logo yang disisipkan ke dalam citra host (logo.png → biner 32×32) |
| **YCbCr** | Ruang warna yang memisahkan luminansi (Y) dari krominans (Cb, Cr) |
