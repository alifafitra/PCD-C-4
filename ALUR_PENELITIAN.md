# Alur Penelitian dan Implementasi Program

## 1. Tujuan dan Batas Dokumentasi

Dokumen ini menjelaskan alur program watermarking citra digital Hybrid DWT-DCT-QIM berdasarkan implementasi Python yang berjalan dari `main.py`. Acuan teknis utama adalah `config.py` dan fungsi dalam `modules/`. Dokumen ini menjelaskan input, preprocessing, embedding, serangan, extraction, evaluasi, dan penyimpanan hasil. Dokumentasi ini tidak membahas tampilan halaman HTML.

Program membandingkan enam kanal pembawa: R, G, B dari RGB serta Y, Cb, Cr dari YCbCr. Satu kanal diproses untuk setiap kombinasi host dan watermark. Ekstraksi bit tidak memerlukan host asli atau watermark referensi; watermark asli tetap diperlukan untuk menghitung metrik robustness.

## 2. Konfigurasi dan Titik Masuk

`main.py` menerima argumen `--repeats`, `--delta`, `--seed`, `--output-dir`, dan `--no-visuals`. Nilai default berasal dari konfigurasi dan runner:

| Pengaturan | Default | Sumber |
|---|---:|---|
| Host | `4.2.03.png` | `modules/experiment_runner.py` |
| Watermark | `logo.png` | `modules/experiment_runner.py` |
| Kanal | R, G, B, Y, Cb, Cr | `config.py` |
| Ukuran watermark | 32 × 32 bit | `config.py` |
| Delta QIM | 60.0 | `config.py` |
| Ulangan serangan acak | 1 | `modules/experiment_runner.py` dan `main.py` |
| Seed dasar | 42 | `modules/experiment_runner.py` dan `main.py` |
| Direktori hasil | `outputs/` | `config.py` |

Nilai `--delta`, `--repeats`, `--seed`, dan direktori output dapat diganti lewat CLI. Jika visualisasi aset eksperimen aktif, runner juga membuat berkas gambar tahapan dan manifest di `outputs/visual_results/`. Opsi `--no-visuals` melewati penyimpanan aset visual tersebut. Setelah eksperimen, `main.py` meneruskan baris hasil ke `modules/report_generator.py`.

## 3. Urutan Eksekusi

```mermaid
flowchart TD
    A[main.py: argumen dan konfigurasi] --> B[Load host dan watermark]
    B --> C[Preprocessing host dan watermark]
    C --> D{Untuk setiap host, watermark, dan kanal}
    D --> E[Embedding sekali pada kanal]
    E --> F[No Attack: extraction dan evaluasi]
    E --> G[Serangan pada salinan kanal watermarked]
    G --> H[Extraction dan evaluasi tiap variasi]
    F --> I[Baris hasil dan checkpoint JSONL]
    H --> I
    I --> J[CSV, tabel ringkasan, grafik PNG, ringkasan teks]
    I --> K{Visual aset aktif?}
    K -->|Ya| L[Gambar tahapan dan visual_manifest.json]
    K -->|Tidak| M[Selesai]
    J --> M
    L --> M
```

`run_all_experiments()` menjalankan kombinasi dan mengirim setiap baris hasil ke callback checkpoint/progress yang tersedia. Untuk konfigurasi default saat ini terdapat satu host, satu watermark, enam kanal, dan sembilan kondisi per kanal: satu No Attack serta delapan variasi serangan. Jumlah yang diharapkan adalah **54 baris**. Ulangan serangan acak akan menambah jumlah baris jika `--repeats` lebih besar dari satu.

## 4. Input dan Preprocessing

### 4.1 Pembacaan citra

`modules/image_loader.py` mencari host di `dataset/host/` dan watermark di `dataset/watermark/`. Berkas yang didukung adalah PNG, JPG, dan JPEG. OpenCV membaca data tanpa membuang kanal terlebih dahulu (`IMREAD_UNCHANGED`), kemudian loader menormalisasi hasil menjadi RGB `uint8`:

- Citra grayscale direplikasi ke tiga kanal.
- Data BGR dari OpenCV diubah ke urutan RGB.
- Citra RGBA dikompositkan di atas latar putih sebelum kanal alpha dibuang.
- Data `uint16` dikonversi ke `uint8` dengan pembagian 257 dan pembulatan.

### 4.2 Citra host

`preprocess_host()` memvalidasi bahwa host berupa array RGB `(H, W, 3)` bertipe `uint8`, lalu mengembalikan salinan. Fungsi ini tidak melakukan resize atau normalisasi nilai piksel. Ukuran host yang digunakan eksperimen utama adalah 512 × 512; ukuran itu berasal dari dataset, bukan resize otomatis oleh preprocessing.

### 4.3 Citra watermark

`preprocess_watermark()` melakukan tahapan berikut:

1. Mengubah RGB menjadi grayscale dengan konversi RGB OpenCV; citra 2D disalin apa adanya.
2. Jika rasio aspek bukan persegi, menambahkan padding putih simetris agar menjadi persegi.
3. Mengubah ukuran menjadi 32 × 32 menggunakan interpolasi area.
4. Membinarisasi dengan ambang Otsu. Piksel terang menjadi 1 dan gelap menjadi 0.
5. Memvalidasi ukuran, tipe `uint8`, dan nilai biner `{0, 1}`.

Kebijakan tersebut dikendalikan oleh `WATERMARK_SIZE`, `WATERMARK_KEEP_ASPECT`, `WATERMARK_INTERPOLATION`, dan `WATERMARK_THRESHOLD_METHOD` pada `config.py`.

## 5. Pemisahan dan Rekonstruksi Kanal

`modules/color_conversion.py` menyediakan pemisahan kanal dan perakitan kembali citra. Kanal RGB diambil langsung dari array RGB. Untuk YCbCr, host dikonversi dari RGB menggunakan transformasi BT.601 dan direpresentasikan sebagai `float64`; kanal tidak dibulatkan pada tahap pemisahan.

`config.ALL_CHANNELS` menetapkan urutan R, G, B, Y, Cb, Cr. Pada kanal RGB, hasil embedding menggantikan kanal pembawa terkait, sementara dua kanal RGB lain berasal dari host. Pada kanal YCbCr, hasil kanal pembawa ditempatkan kembali bersama dua kanal YCbCr lain dari host, kemudian dikonversi kembali menjadi RGB `uint8` untuk aset gambar.

## 6. Embedding Hybrid DWT-DCT-QIM

Embedding dikoordinasikan oleh `modules/experiment_runner.py` melalui `embed_channel()`. Fungsi ini menjalankan satu embedding untuk setiap kombinasi host, watermark, dan kanal; embedding yang sama dipakai oleh skenario No Attack dan seluruh variasi serangan kanal tersebut.

### 6.1 Haar DWT dan subband LL

`prepare_embedding_coefficients()` pada `modules/hybrid_dwt_dct.py` memanggil Haar DWT level 1 dengan mode `periodization` melalui `modules/dwt_haar.py`. Kanal dikonversi menjadi `float64` dan diuraikan menjadi LL, LH, HL, dan HH. Subband LL diteruskan ke tahap DCT; tiga subband detail disimpan dalam konteks transformasi untuk rekonstruksi.

Untuk host dataset 512 × 512, setiap subband berukuran 256 × 256. Ukuran dapat berbeda mengikuti dimensi input yang valid.

### 6.2 Blok DCT dan lokasi koefisien

`modules/dct_transform.py` membagi LL menjadi blok non-overlapping 8 × 8 dan menerapkan DCT tipe II dengan normalisasi ortonormal. `hybrid_dwt_dct.py` memilih koefisien pada posisi `(2, 3)` dari blok-blok secara raster (kiri ke kanan, lalu atas ke bawah). Pada LL berukuran 256 × 256 tersedia kisi 32 × 32 blok, sesuai dengan 1.024 bit watermark.

### 6.3 Kuantisasi QIM dan rekonstruksi

`modules/qim_embedding.py` menyisipkan bit dengan dua lattice kuantisasi yang bergeser setengah langkah. Delta default adalah 60.0 dan nilai yang sama dipakai saat extraction. Setelah koefisien terpilih diubah, program mengganti koefisien dalam blok DCT, menerapkan inverse DCT, lalu inverse DWT bersama subband detail asli. Hasil kanal float64 dibulatkan dan di-clip ke `[0, 255]` untuk membentuk `base_u8`, yaitu kanal ter-watermark yang menjadi sumber extraction dan serangan.

## 7. Skenario Serangan dan Extraction

`DEFAULT_ATTACK_GRID` di `modules/experiment_runner.py` menetapkan variasi berikut:

| Kondisi | Parameter | Acak |
|---|---|---|
| No Attack | Tidak ada | Tidak |
| Gaussian Noise | Variance 0.001 dan 0.005 | Ya |
| Salt and Pepper | Amount 0.01 dan 0.03 | Ya |
| JPEG Compression | Quality 50 dan 20 | Tidak |
| Median Filtering | Kernel 3 dan 5 | Tidak |

Setiap serangan diterapkan **secara terpisah pada kanal pembawa** (`base_u8`), bukan pada keenam kanal sekaligus. Fungsi serangan menghasilkan kanal 2D `uint8`; kanal tersebut dipakai untuk extraction. Noise acak diberi seed turunan dari seed dasar, nama serangan, parameter, dan nomor ulangan memakai CRC32 dan `numpy.random.SeedSequence`. Derivasi seed tidak bergantung pada kanal, sehingga variasi noise yang bersesuaian dapat dibandingkan antar kanal.

Untuk setiap skenario, `_extract()` di `experiment_runner.py` mengirim kanal yang diuji ke `extract_dct_coefficients()`, yang mengulang Haar DWT, pemrosesan blok DCT, dan pemilihan posisi koefisien yang sama. `extract_watermark_qim()` pada `modules/qim_extraction.py` memilih bit berdasarkan lattice QIM terdekat dan mengembalikan array biner 32 × 32. Extraction tidak memerlukan host asli atau bit watermark asli; keduanya tetap digunakan oleh evaluasi.

## 8. Evaluasi Metrik

Perhitungan dilakukan dalam `modules/evaluation.py`; pemilihan pasangan array ditentukan oleh runner.

### 8.1 No Attack

- `PSNR_channel` dan `SSIM_channel`: kanal host asli dibandingkan dengan kanal hasil embedding float64 sebelum pembulatan/clip.
- `PSNR_rgb` dan `SSIM_rgb`: host RGB asli dibandingkan dengan RGB hasil perakitan embedding yang sudah menjadi `uint8`. Metrik RGB bersifat tambahan.
- `NCC` dan `BER`: watermark biner asli dibandingkan dengan hasil extraction dari `base_u8`.
- `PSNR_attack` dan `SSIM_attack` tidak dihitung.

### 8.2 With Attack

- `NCC` dan `BER`: watermark biner asli dibandingkan dengan hasil extraction setelah serangan.
- Dalam pemanggilan aktual `run_attack_experiment()`, `PSNR_attack` dan `SSIM_attack` menerima `emb.original` sebagai referensi serta kanal hasil serangan sebagai pembanding. Dengan demikian pasangan yang dihitung adalah **kanal host asli terhadap kanal setelah embedding dan serangan**; nilainya mencakup distorsi embedding dan serangan.
- `PSNR_rgb` dan `SSIM_rgb` tidak dihitung pada baris serangan.

`calculate_psnr()` menggunakan data range tetap 255. `calculate_ssim()` menggunakan `scikit-image` dengan data range 255, channel axis terakhir untuk RGB, dan window default 7 × 7. `calculate_ncc()` menghitung korelasi Pearson zero-mean dan dapat menghasilkan NaN jika korelasi tidak terdefinisi untuk array konstan yang tidak identik. `calculate_ber()` menghitung proporsi bit yang berbeda dan menolak ukuran atau nilai non-biner yang tidak valid.

## 9. Pengelolaan dan Pelaporan Hasil

### 9.1 Runner dan checkpoint

`run_all_experiments()` memuat dan mem-preprocess semua input sekali, lalu mengiterasi host, watermark, dan kanal. Baris hasil memuat ID skenario, identitas input, kanal, kondisi, jenis dan parameter serangan, seed, Delta, metrik, status, dan informasi error jika skenario gagal. Bila `checkpoint_path` diberikan, setiap baris ditulis ke JSONL segera setelah selesai; file checkpoint dibuka ulang dalam mode tulis pada awal run, sehingga bukan mekanisme resume.

`main.py` menetapkan checkpoint ke `outputs/metrics/checkpoint.jsonl`, kecuali direktori output diganti lewat CLI. Setelah runner selesai, `generate_all_reports()` di `modules/report_generator.py` menulis:

- Data hasil lengkap ke `metrics/experiment_results.csv`.
- Ringkasan No Attack, With Attack, dan per serangan sebagai tiga CSV.
- Ringkasan deskriptif ke `metrics/experiment_summary.txt`.
- Grafik PSNR, SSIM, NCC, dan BER ke `figures/`.

Jika visual aset diaktifkan, `modules/visual_manager.py` menyimpan citra original/preprocessing, embedding, hasil serangan, dan extraction di `visual_results/`, serta membentuk `visual_manifest.json`. Kegagalan pemuatan atau pemrosesan skenario dicatat sebagai baris berstatus `failed`; metrik yang gagal tidak diisi dengan nol.

## 10. Peta Modul dan Pengujian

| Modul | Peran dalam alur |
|---|---|
| `image_loader.py`, `preprocessing.py` | Membaca, menormalisasi, memvalidasi, dan mempersiapkan host/watermark |
| `color_conversion.py` | Memisahkan dan merakit kanal RGB/YCbCr |
| `dwt_haar.py`, `dct_transform.py`, `hybrid_dwt_dct.py` | Transformasi, pemilihan koefisien, dan rekonstruksi kanal |
| `qim_embedding.py`, `qim_extraction.py` | Menyisipkan dan mengambil kembali bit dengan QIM |
| `attack_simulation.py` | Implementasi empat keluarga serangan |
| `evaluation.py` | Menghitung PSNR, SSIM, NCC, dan BER |
| `experiment_runner.py` | Mengatur kombinasi, skenario, seed, checkpoint, dan visual manager |
| `report_generator.py` | Membuat CSV hasil/ringkasan, grafik, dan ringkasan teks |
| `visual_manager.py` | Menyimpan aset eksperimen dan membangun manifest/viewer |
| `main.py`, `config.py` | CLI, parameter bersama, dan direktori proyek |

Folder `tests/` berisi pengujian unit per modul dan pengujian integrasi pipeline, termasuk runner, pelaporan, transformasi, metrik, dan pengelolaan visual. Keberadaan pengujian tersebut tidak menyatakan bahwa seluruh suite baru saja dijalankan; hasil eksekusi harus dilaporkan terpisah dari dokumentasi alur.

## 11. Batas Verifikasi

Nilai konfigurasi dan urutan proses dalam dokumen ini ditelusuri dari kode sumber. Perhitungan jumlah default 54 berasal dari enam kanal dikali satu No Attack ditambah delapan variasi serangan dengan satu ulangan. Jika konfigurasi, grid serangan, atau fungsi metrik berubah, bagian terkait perlu diperbarui berdasarkan implementasi terbaru.
