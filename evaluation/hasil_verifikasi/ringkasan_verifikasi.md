# Ringkasan Verifikasi Metrik Tersimpan — AutoValue

**Penanggung jawab:** Tarisha Ramadhanty (NIM 2023520053), Machine Learning Evaluation Analyst  
**Sifat dokumen:** hasil yang dibuat otomatis oleh `evaluation/verifikasi_metrik_tersimpan.py`. 
Angka pada bagian *hasil evaluasi asli* disalin apa adanya dari artefak proyek; angka pada bagian *verifikasi ulang* dan *analisis tambahan* adalah hasil script ini.

## Sumber data yang dibaca (read-only)

| Sumber | SHA-256 saat script dijalankan |
|---|---|
| `model/evaluation_metrics.json` | `c7ba62f204c42dabef0237ae56220833d1722a3fe77bc0c7af57d0d2ca10d85a` |
| `model/model_metadata.json` | `02dad00b7b7b2d49174d05e9fab30e235766bc2e9446bb1f5114b47eb1cb90b6` |
| `dataset/processed/data_bersih.csv` | `1a6bdd3bbb1b55a7065018ac70e1e425de70a733e4137208b3a59b8ffb9aa136` |

- Metode: perhitungan pustaka standar; residual = aktual − prediksi; toleransi R² absolut/relatif 10⁻⁹, MAE/RMSE absolut Rp0,0001 dan relatif 10⁻⁹; kuantil interpolasi linear; std CV populasi (ddof=0).
- Status verifikasi keseluruhan: **PASS** (26 PASS, 0 FAIL).

## 1. Hasil evaluasi asli proyek (kutipan artefak, bukan hitung ulang)

| Evaluasi asli | R² | MAE (Rp) | RMSE (Rp) |
|---|---:|---:|---:|
| Training | 0.882348 | 12.191.521,61 | 22.609.854,65 |
| Testing | 0.659571 | 19.863.289,83 | 40.643.272,23 |
| Baseline mean | -0.024753 | 50.600.338,30 | 70.515.578,70 |

- Metrik testing asli yang dikutip: R² 0.659571, MAE Rp19.863.289,83, RMSE Rp40.643.272,23.
- Varasi antar-fold CV dan nilai design-matrix/koefisien dikutip di JSON; tidak dihitung ulang oleh script ini (lihat keterbatasan pada JSON).

## 2. Hasil verifikasi ulang oleh script ini

- n pasangan testing: 122 (ekspektasi snapshot audit: 122).
- R² hitung ulang: 0.6595711366; MAE: Rp19.863.289,83; RMSE: Rp40.643.272,23.

| Pemeriksaan | Status |
|---|---|
| R2 testing (122 pasangan tersimpan) | PASS |
| MAE testing (IDR) | PASS |
| RMSE testing (IDR) | PASS |
| Jumlah pasangan testing tersimpan | PASS |
| Total hitungan histogram residual tersimpan | PASS |
| Jumlah prediksi nonpositif (predicted <= 0) | PASS |
| Kuantil |error| 0.5 (IDR) | PASS |
| Kuantil |error| 0.9 (IDR) | PASS |
| Kuantil |error| 0.95 (IDR) | PASS |
| Korelasi |residual| vs fitted | PASS |
| CV basic: mean r2 | PASS |
| CV basic: std r2 | PASS |
| CV basic: mean mae | PASS |
| CV basic: std mae | PASS |
| CV basic: mean rmse | PASS |
| CV basic: std rmse | PASS |
| CV extended: mean r2 | PASS |
| CV extended: std r2 | PASS |
| CV extended: mean mae | PASS |
| CV extended: std mae | PASS |
| CV extended: mean rmse | PASS |
| CV extended: std rmse | PASS |
| Jumlah observasi didukung API (hitung ulang) | PASS |
| MAE subset didukung API (IDR) | PASS |
| RMSE subset didukung API (IDR) | PASS |
| R2 subset didukung API | PASS |

## 3. Analisis tambahan Tarisha — generalisasi

- Selisih R² training − testing: 0.222777.
- Kenaikan MAE testing terhadap training: 62.93%.
- Kenaikan RMSE testing terhadap training: 79.76%.
- Penurunan MAE testing terhadap baseline: 60.74%.
- Penurunan RMSE testing terhadap baseline: 42.36%.
- Persentase adalah aritmetika turunan dari metrik asli tersimpan. Kesenjangan training-testing dibaca sebagai indikasi gap generalisasi; script ini tidak menyimpulkan overfitting secara definitif hanya dari kesenjangan tersebut.

| Konfigurasi CV | Mean R² | Rentang R² fold | Mean RMSE (Rp) | Std RMSE (Rp) |
|---|---:|---|---:|---:|
| basic | 0.267893 | 0.2131–0.3523 | 55.610.521,80 | 4.044.955,05 |
| extended | 0.546212 | 0.2240–0.6777 | 43.400.569,40 | 8.235.143,86 |

## 4. Analisis tambahan Tarisha — cakupan API (pemetaan hash terverifikasi)

- Metode pemetaan: Gabungan source_record_hash pada visualization.actual_vs_predicted dengan source_record_hash pada data_bersih.csv; himpunan training diturunkan dari reproducibility.train_hashes. Urutan baris CSV tidak dipakai dan harga tidak dipakai sebagai kunci gabungan.

| Kelompok | n | R² | MAE (Rp) | RMSE (Rp) |
|---|---:|---:|---:|---:|
| Seluruh testing | 122 | 0.659571 | 19.863.289,83 | 40.643.272,23 |
| Didukung API | 100 | 0.756504 | 15.110.535,10 | 29.597.531,41 |
| Tidak didukung API | 22 | 0.506316 | 41.466.720,44 | 71.961.932,47 |

- Metrik seluruh testing adalah metrik utama. Subset didukung API tidak menggantikannya.

## 5. Analisis tambahan Tarisha — error ekstrem dan sensitivitas

- Kontribusi 5 absolute error terbesar terhadap total squared error testing: 72.17%.
- Rincian identitas dan kontribusi per observasi ada pada `tabel_error_ekstrem.csv`.

| Error terbesar dikeluarkan (kumulatif) | n tersisa | MAE (Rp) | RMSE (Rp) |
|---:|---:|---:|---:|
| 0 | 122 | 19.863.289,83 | 40.643.272,23 |
| 1 | 121 | 17.628.548,29 | 31.132.067,29 |
| 2 | 120 | 16.427.052,21 | 27.551.773,28 |
| 3 | 119 | 15.456.424,53 | 24.883.938,93 |
| 4 | 118 | 14.712.370,53 | 23.110.729,54 |
| 5 | 117 | 14.125.956,89 | 21.893.644,09 |

## 6. Analisis tambahan Tarisha — ketidakpastian metrik (bootstrap kondisional)

- Metode: percentile bootstrap, B=2000, seed=42, tingkat kepercayaan 95%.
- Unit resampling: kelompok vehicle_group dari data_bersih.csv via source_record_hash (jumlah kelompok: 122; semua kelompok tunggal: True).
- Seluruh kelompok testing berisi satu observasi, sehingga resampling kelompok setara dengan resampling per observasi. Keterbatasan ini dilaporkan apa adanya.
- Replikasi R² tidak valid: 0; Replikasi dengan SS_tot = 0 (varians harga aktual nol) tidak memiliki R2 terdefinisi; replikasi tersebut dikeluarkan dari distribusi R2 bootstrap dan jumlahnya dilaporkan.

| Metrik | Titik estimasi testing (artefak) | Interval bootstrap 95% |
|---|---:|---|
| R² | 0.659571 | [0.528186, 0.824477] |
| MAE (Rp) | 19.863.289,83 | [Rp14.415.960,88, Rp26.683.571,06] |
| RMSE (Rp) | 40.643.272,23 | [Rp24.458.218,95, Rp57.402.170,21] |

- Interpretasi: Interval bersifat kondisional terhadap model yang sudah dilatih dan sampel testing yang tersedia, dengan asumsi resampling observasi/kelompok sebagaimana di atas. Interval ini bukan prediction interval bagi harga satu kendaraan, dan tidak mencakup ketidakpastian retraining, pemilihan split berbeda, maupun perubahan distribusi pasar.

## 7. Analisis yang belum dapat dilakukan / di luar script ini

- Metrik training dan baseline tidak dihitung ulang oleh script ini (memerlukan data training dan pelatihan); nilai keduanya dikutip dari artefak asli dan hanya dibandingkan secara aritmetika.
- Fold-level cross-validation tidak dijalankan ulang; script ini hanya memverifikasi mean/std dari fold metrics yang tersimpan dan menganalisis variasi antar-fold tersebut.
- Rank, condition number, dan koefisien (model_metadata.json) tidak dihitung ulang karena memerlukan matriks transformasi hasil pipeline; nilai tersebut dikutip dari artefak asli.
- Interval prediksi individual belum dikalibrasi pada proyek (interval.status pada artefak asli tetap null) dan tidak dibuat oleh script ini.
- Tidak ada prediction memakai PKL dan tidak ada retraining pada script ini.

## 8. Visualisasi yang dihasilkan script ini

- `evaluation/visualisasi/01_perbandingan_metrik.png`
- `evaluation/visualisasi/02_evaluasi_cakupan_api.png`
- `evaluation/visualisasi/03_error_per_merek.png`
- `evaluation/visualisasi/04_error_per_segmen_harga.png`
- `evaluation/visualisasi/05_sensitivitas_error_ekstrem.png`
- `evaluation/visualisasi/06_bootstrap_confidence_interval.png`

## Keterbatasan umum

- Script ini memverifikasi aritmetika dari pasangan actual–predicted yang *tersimpan*; script ini tidak membuktikan ulang proses pelatihan dan tidak memakai PKL.
- Bootstrap di sini bersifat kondisional (model tetap, sampel tetap).
- Kelompok dengan n < 5 ditandai bukti terbatas pada `tabel_error_per_grup.csv` dan tidak diberi peringkat.
