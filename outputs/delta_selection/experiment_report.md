# Laporan Eksperimen Pemilihan Parameter QIM Delta (Delta Selection)

Tanggal eksekusi: 2026-12-05T14:50:26  
Host: `4.2.03.png` (512 × 512) | Watermark: `logo.png` (32 × 32)  
Kandidat: Δ=40, Δ=60, Δ=80 | Total kombinasi: 162/162 sukses.

## 1. Tujuan Eksperimen

Eksperimen ini menguji tiga kandidat langkah kuantisasi QIM ($\Delta = 40$, $\Delta = 60$, dan $\Delta = 80$) pada seluruh enam kanal warna (`R`, `G`, `B`, `Y`, `Cb`, `Cr`) dan seluruh sembilan kondisi pengujian eksperimen utama untuk mengevaluasi secara empiris *trade-off* antara kualitas visual (*imperceptibility*) dan ketahanan watermark (*robustness*), serta menilai secara objektif apakah penetapan $\Delta = 60{,}0$ pada eksperimen utama memberikan keseimbangan yang memadai.

## 2. Metodologi Singkat

- **Pipeline identik dengan eksperimen utama:** Haar DWT level 1 (*periodization*), subband `LL`, blok `8 × 8` 2D DCT-II ortonormal, koefisien posisi `(2,3)`, serta Uniform Scalar QIM untuk *embedding* dan *blind extraction* dengan langkah kuantisasi yang sama di kedua sisi.
- **Kondisi uji per kanal (9 kondisi):** `No Attack`, `Gaussian Noise` (`0,001` & `0,005`), `Salt and Pepper` (`0,01` & `0,03`), `JPEG Compression` (`50` & `20`, mode *grayscale* 2D per kanal), dan `Median Filtering` (`3×3` & `5×5`), dengan `base_seed = 42` dan `1` pengulangan.
- **Metrik & aturan evaluasi:** `PSNR` dan `SSIM` *no-attack* diukur pada `original` vs `watermarked` `float64`; `NCC` (ZNCC) dan `BER` diukur pada `No Attack` maupun pasca-serangan. Aturan dua gerbang lama (yang hanya memakai JPEG 70 + Gaussian 0,001 tanpa NCC) diganti dengan evaluasi multi-kriteria atas seluruh 4 jenis serangan beserta pemeriksaan batas kelayakan (`BER_no_attack = 0`, `NCC_no_attack = 1`, `PSNR >= 40 dB`, `SSIM >= 0,99`).

## 3. Ringkasan Hasil Keseluruhan (Per Kandidat Delta)

| Δ | PSNR Embed Mean (Worst) dB | SSIM Embed Mean (Worst) | BER0 Max | NCC Attack Mean (Worst) | BER Attack Mean (Worst) | Layak |
|---|---|---|---|---|---|---|
| **40** | 50.83 (50.19) | 0.9981 (0.9961) | 0.0000 | 0.3232 (-0.0460) | 0.3411 (0.5312) | Ya |
| **60** | 47.24 (46.34) | 0.9956 (0.9906) | 0.0000 | 0.5131 (0.0256) | 0.2478 (0.4961) | Ya |
| **80** | 44.57 (43.58) | 0.9919 (0.9825) | 0.0000 | 0.6460 (0.1594) | 0.1827 (0.5068) | Tidak |

## 4. Perbandingan Ketahanan per Jenis Serangan (Rata-rata 6 Kanal × 2 Variasi)

| Δ | BER Gaussian | BER Salt & Pepper | BER JPEG | BER Median | NCC Gaussian | NCC Salt & Pepper | NCC JPEG | NCC Median |
|---|---|---|---|---|---|---|---|---|
| **40** | 0.3641 | 0.4432 | 0.1840 | 0.3730 | 0.2612 | 0.1170 | 0.6301 | 0.2843 |
| **60** | 0.2318 | 0.3565 | 0.0788 | 0.3241 | 0.5268 | 0.2809 | 0.8402 | 0.4046 |
| **80** | 0.1444 | 0.2625 | 0.0269 | 0.2970 | 0.7020 | 0.4613 | 0.9440 | 0.4766 |

## 5. Ringkasan Per Kanal (PSNR/SSIM Embed & Robustness Serangan)

| Δ | Kanal | PSNR Embed (dB) | SSIM Embed | NCC Attack Mean (Worst) | BER Attack Mean (Worst) |
|---|---|---|---|---|---|
| 40 | `R` | 51.05 | 0.9988 | 0.2956 (-0.0368) | 0.3524 (0.5244) |
| 40 | `G` | 51.23 | 0.9991 | 0.2889 (0.0013) | 0.3556 (0.5059) |
| 40 | `B` | 50.86 | 0.9990 | 0.2740 (-0.0069) | 0.3590 (0.5068) |
| 40 | `Y` | 51.12 | 0.9989 | 0.3071 (0.0230) | 0.3469 (0.4990) |
| 40 | `Cb` | 50.52 | 0.9968 | 0.3830 (-0.0460) | 0.3179 (0.5312) |
| 40 | `Cr` | 50.19 | 0.9961 | 0.3904 (-0.0265) | 0.3146 (0.5146) |
| 60 | `R` | 47.56 | 0.9972 | 0.5030 (0.0608) | 0.2495 (0.4746) |
| 60 | `G` | 47.61 | 0.9979 | 0.4771 (0.0256) | 0.2615 (0.4912) |
| 60 | `B` | 47.57 | 0.9978 | 0.4744 (0.0470) | 0.2605 (0.4785) |
| 60 | `Y` | 47.68 | 0.9976 | 0.4959 (0.0329) | 0.2526 (0.4834) |
| 60 | `Cb` | 46.68 | 0.9924 | 0.5674 (0.0768) | 0.2297 (0.4609) |
| 60 | `Cr` | 46.34 | 0.9906 | 0.5609 (0.1052) | 0.2330 (0.4961) |
| 80 | `R` | 44.96 | 0.9949 | 0.6382 (0.2046) | 0.1827 (0.4424) |
| 80 | `G` | 45.12 | 0.9964 | 0.6194 (0.1953) | 0.1918 (0.4346) |
| 80 | `B` | 44.84 | 0.9960 | 0.6126 (0.1594) | 0.1941 (0.4541) |
| 80 | `Y` | 44.99 | 0.9957 | 0.6347 (0.2061) | 0.1847 (0.4443) |
| 80 | `Cb` | 43.91 | 0.9859 | 0.6850 (0.2162) | 0.1715 (0.4834) |
| 80 | `Cr` | 43.58 | 0.9825 | 0.6859 (0.2670) | 0.1713 (0.5068) |

## 6. Analisis Trade-Off Imperceptibility dan Robustness

1. **Tren imperceptibility:** Kenaikan langkah kuantisasi dari `Δ = 40` ke `Δ = 80` menurunkan rata-rata `PSNR_embed` dari **50.83 dB** (terburuk 50.19 dB) menjadi **44.57 dB** (terburuk 43.58 dB), dengan `SSIM_embed_worst` dari 0.9961 ke 0.9825.
2. **Tren ketahanan lintas serangan:** `Δ = 40` mencatat `BER_attack_mean = 0.3411` (`NCC_attack_mean = 0.3232`), `Δ = 60` mencatat `BER_attack_mean = 0.2478` (`NCC_attack_mean = 0.5131`), dan `Δ = 80` mencatat `BER_attack_mean = 0.1827` (`NCC_attack_mean = 0.6460`).
3. **Perbandingan per jenis serangan (`Δ = 40 / 60 / 80`):** Gaussian BER `0.3641 / 0.2318 / 0.1444`; Salt & Pepper BER `0.4432 / 0.3565 / 0.2625`; JPEG BER `0.1840 / 0.0788 / 0.0269`; Median BER `0.3730 / 0.3241 / 0.2970`.
4. **Sensitivitas kanal krominansi:** Kanal `Cr` mencatat `PSNR_embed` terendah pada setiap kandidat: `46.34 dB` (`SSIM 0.9906`) pada `Δ = 60` dan `43.58 dB` (`SSIM 0.9825`) pada `Δ = 80`.

## 7. Kesimpulan dan Rekomendasi Parameter

- **Imperceptibility tertinggi (keseluruhan kandidat):** `Δ = 40` (PSNR rata-rata tertinggi dan SSIM terbaik).
- **Robustness rata-rata tertinggi (keseluruhan kandidat):** `Δ = 80` (BER rata-rata terendah dan NCC rata-rata tertinggi lintas 4 serangan), namun tidak memenuhi ambang ketat `SSIM >= 0,99` pada kanal krominansi (`Cb = 0,9859`, `Cr = 0,9825`).
- **Robustness terbaik di antara kandidat yang lolos seluruh syarat kelayakan (`PSNR >= 40 dB` & `SSIM >= 0,99`):** `Δ = 60`.
- **Kandidat dengan keseimbangan skor komposit tertinggi (50% PSNR + 50% BER/NCC):** `Δ = 60`.
- **Evaluasi terhadap Δ = 60:** Secara objektif, `Δ = 60` menempati posisi kompromi antara `Δ = 40` (PSNR tertinggi `50,83 dB`, namun rentan pada serangan berat dengan `BER_attack_mean = 0,3411`) dan `Δ = 80` (`BER_attack_mean` terbaik `0,1827`, tetapi `PSNR_worst` turun ke `43,58 dB` serta `SSIM` pada `Cb`/`Cr` berada di bawah `0,99`). Dengan menjaga seluruh enam kanal di atas `46,3 dB` (`SSIM >= 0,9906`) dan menurunkan `BER` rata-rata sebesar `0,0933` poin dibanding `Δ = 40`, pemilihan `Δ = 60` untuk eksperimen utama dapat dipertanggungjawabkan sebagai titik kompromi yang rasional bila batas `SSIM >= 0,99` diterapkan; apabila kelonggaran SSIM ke `>= 0,98` diizinkan demi ketahanan noise maksimal, `Δ = 80` lebih unggul secara ketahanan.
