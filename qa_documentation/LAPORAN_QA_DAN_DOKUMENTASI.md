# Laporan QA Black-Box Testing & Dokumentasi Teknis AutoValue

## 1. Identitas Penanggung Jawab

| Item | Keterangan |
|---|---|
| Nama | M.IDRIS AINUL YAQIN |
| NIM | 2023520027 |
| Kelompok | 1 |
| Mata Kuliah | Data Science |
| Peran | **QA Black-Box Testing & Technical Documentation** |
| Proyek | **AutoValue** — Sistem Estimasi & Analisis Harga Mobil Bekas di Indonesia Berbasis Web Menggunakan Regresi Linear Berganda dan Metodologi CRISP-DM |
| Algoritma | Multiple Linear Regression (`LinearRegression`) |
| Tahap Tanggung Jawab | Pengujian Black-Box (Aplikasi, `.pkl`, Database), Pemeriksaan Kerapian UI/UX, serta Audit & Penyusunan Dokumentasi Teknis (`README.md`, `docs/`, Laporan Proyek) |

Laporan ini merupakan dokumentasi resmi kontribusi peran **QA Black-Box Testing & Technical Documentation**. Seluruh pengujian dijalankan langsung terhadap layanan aplikasi aktif, sedangkan pembedaan antara karya kelompok sebelumnya dan kontribusi spesifik peran ini dijelaskan secara tegas pada Bagian 4.

---

## 2. Latar Belakang Pengujian & Dokumentasi

Pada tahap pengembangan sebelumnya, kelompok telah menyelesaikan notebook CRISP-DM, melatih model Multiple Linear Regression (`model/model_kelompok.pkl`), menyiapkan skema MySQL, serta membangun backend FastAPI dan frontend SvelteKit. Agar sistem siap didemonstrasikan secara meyakinkan kepada pengampu, diperlukan verifikasi independen dari sudut pandang pengguna akhir (**Black-Box Testing**) serta konsolidasi dokumentasi teknis untuk menjawab enam pertanyaan berikut:

1. Apakah seluruh komponen sistem (MySQL, model `.pkl`, FastAPI, dan frontend SvelteKit) berjalan terintegrasi tanpa error?
2. Apakah prediksi yang dihasilkan oleh `model/model_kelompok.pkl` melalui endpoint web **konsisten 100%** dengan hasil perhitungan di notebook?
3. Bagaimana respons aplikasi saat menerima input demo baru yang belum pernah dilihat model, serta apakah riwayat prediksinya benar-benar tersimpan ke database MySQL?
4. Bagaimana perilaku sistem terhadap input tidak valid (*negative cases*) dan kondisi batas (*boundary cases*, termasuk ekstrapolasi numerik, benchmark tanpa pembanding, dan batas batch)?
5. Apakah antarmuka web SvelteKit rapi secara visual (desktop & mobile, *light/dark mode*), bebas dari error tipe/build, dan mematuhi batasan Data Science?
6. Apakah seluruh dokumentasi teknis (`README.md`, `app/frontend/README.md`, `docs/`, dan laporan proyek) lengkap dan sinkron dengan kode aktual?

---

## 3. Tujuan Pekerjaan Peran

1. **Menyusun dan mengeksekusi 20 skenario pengujian Black-Box** dalam satu skrip terotomatisasi ([`jalankan_blackbox_qa.py`](jalankan_blackbox_qa.py)) yang mencakup seluruh 19 endpoint API, frontend web, validasi negatif, *boundary analysis*, konsistensi `.pkl`, dan persistensi MySQL.
2. **Memeriksa kerapian antarmuka (UI/UX) dan kestabilan build frontend** melalui `npm run check`, `npm run build`, penelaahan komponen Svelte, serta inspeksi visual screenshot desktop & mobile.
3. **Mengaudit seluruh dokumentasi teknis proyek**, mengidentifikasi celah dokumentasi (`docs/` yang direferensikan di `README.md`), serta menyusun spesifikasi desain database dan kontrak integrasi frontend yang terverifikasi langsung dari kode sumber.

---

## 4. Ruang Lingkup Kontribusi

### 4.1 Yang Dikerjakan Anggota Kelompok Lain (Bukan Klaim Peran Ini)
- Eksplorasi data, pemilihan fitur CV, pelatihan pipeline, dan penulisan [notebook/analisis_crisp_dm.ipynb](../notebook/analisis_crisp_dm.ipynb).
- Artefak model terlatih (`model/model_kelompok.pkl`, `model_metadata.json`, `evaluation_metrics.json`) serta evaluasi metrik Tahap 2 pada folder `evaluation/`.
- Implementasi kode sumber backend (`app/`), migrasi database (`database/`), dan kode antarmuka SvelteKit (`app/frontend/`).

### 4.2 Kontribusi Spesifik Peran QA Black-Box Testing & Technical Documentation
Seluruh artefak berikut berada di dalam folder `qa_documentation/` dan dapat direproduksi ulang dengan satu perintah:

| Kontribusi | Wujud File |
|---|---|
| Skrip pengujian black-box & audit dokumentasi otomatis | `qa_documentation/jalankan_blackbox_qa.py` |
| Hasil eksekusi lengkap (JSON, Markdown, CSV) | `qa_documentation/hasil_pengujian/ringkasan_blackbox.json`, `ringkasan_blackbox.md`, `tabel_uji_blackbox.csv` |
| Inventaris audit dokumentasi & UI routes/screenshots | `qa_documentation/hasil_pengujian/audit_dokumentasi_dan_ui.csv` |
| 3 visualisasi hasil pengujian & latensi | `qa_documentation/visualisasi/01_ringkasan_hasil_blackbox.png` s/d `03_latensi_endpoint_api.png` |
| Dokumentasi teknis pelengkap (`docs/`) yang sebelumnya belum tersedia | `qa_documentation/dokumentasi_teknis/DATABASE_DESIGN.md`, `FRONTEND_INTEGRATION.md` |
| Laporan peran terpadu ini | `qa_documentation/LAPORAN_QA_DAN_DOKUMENTASI.md` |

---

## 5. Metodologi Pengujian & Audit

### 5.1 Teknik Black-Box Testing
- **Equivalence Partitioning:** Memisahkan input menjadi partisi valid (kategori dikenal + kombinasi merek–model valid) dan partisi tidak valid (merek asing, kombinasi merek–model salah, field ekstra tak dikenal).
- **Boundary Value Analysis (BVA):** Menguji batas tahun (`1800` vs `2025`), batas jarak tempuh (`-10` vs `300.000` km), batas jumlah batch (`50` vs `51` item), serta benchmark tanpa kecocokan historis (tahun `1995`).
- **Model Parity Testing:** Membandingkan output `POST /predict/batch` terhadap `notebook_prediction` pada 5 sampel uji di `model/model_metadata.json` (`reproducibility.verification.api_samples`) dengan toleransi `< 1e-6 IDR`.
- **Database Persistence Check:** Memeriksa field `history_saved=true` pada respons `POST /predict`, kemudian memverifikasi keberadaan `prediction_code` yang sama pada `GET /predictions/history/{id}`.

### 5.2 Lingkungan & Checksum Artefak Sumber saat Pengujian

Pengujian dieksekusi pada stack lokal aktif (`MariaDB 10.4.32`, `FastAPI` pada `http://127.0.0.1:5001`, dan `SvelteKit` pada `http://localhost:5173`):

| File Sumber (Read-Only) | SHA-256 |
|---|---|
| `model/model_kelompok.pkl` | `e527aa3503cf77731dca52df8c7c11a4539540776ed8650f1da474edee1eebc9` |
| `model/model_metadata.json` | `02dad00b7b7b2d49174d05e9fab30e235766bc2e9446bb1f5114b47eb1cb90b6` |
| `model/evaluation_metrics.json` | `c7ba62f204c42dabef0237ae56220833d1722a3fe77bc0c7af57d0d2ca10d85a` |
| `dataset/data_mentah.csv` | `06dda27f548d2f0d9816f033c89f465e1ba39f555e273d43b2444400eab08963` |
| `dataset/processed/data_bersih.csv` | `1a6bdd3bbb1b55a7065018ac70e1e425de70a733e4137208b3a59b8ffb9aa136` |

---

## 6. Hasil Eksekusi Pengujian Black-Box (20/20 PASS)

Seluruh **20 skenario uji** lulus (`100.0% PASS`) pada eksekusi langsung terhadap server aktif.

### 6.1 Matriks Hasil Pengujian

| ID | Kategori | Target | Input Ringkas | Ekspektasi | Hasil Aktual | Latensi | Status |
|---|---|---|---|---|---|---|---|
| `BB-01` | Sistem | `GET /health` | Tanpa parameter | HTTP `200`; `api`, `model`, `database` = `True` | HTTP `200`; `healthy=True`; seluruh komponen `True` | 944,54 ms | **PASS** |
| `BB-02` | Frontend | `GET http://localhost:5173` | Akses root web | HTTP `200`; HTML aplikasi tersaji | HTTP `200`; `html_bytes=1550` | 1162,02 ms | **PASS** |
| `BB-03` | Sistem | `GET /metadata` | Tanpa parameter | `17` fitur, `IDR`, `brand_models` | HTTP `200`; `17` fitur; versi `1.0.0-e527aa3503cf` | 156,56 ms | **PASS** |
| `BB-04` | Sistem | `GET /docs & /openapi.json` | Cek Swagger & OpenAPI | HTTP `200`; `>= 19` endpoint | `docs=200`, `openapi=200`, `total_paths=19` | 98,10 ms | **PASS** |
| `BB-05` | Konsistensi PKL | `POST /predict/batch` | `5` sampel `api_samples` notebook | Selisih `< 1e-6` IDR & semua tersimpan | `max_abs_diff=0.0000000000 IDR`; `all_history_saved=True` | 139,10 ms | **PASS** |
| `BB-06` | Prediksi Demo | `POST /predict` | `Toyota AVANZA G 1.3` 2019, 45.000 km, `offered=165 jt` | Estimasi `> 0`, `below_estimate`, tersimpan | `Rp209.199.536,05`; `below_estimate`; `PRD-046b03211d8441ee8e9d7b5db3d8ec1a` | 16,56 ms | **PASS** |
| `BB-07` | Prediksi Demo | `POST /predict` | `Toyota AVANZA G 1.3` 2019, `offered=350 jt` | `market_comparison.status = above_estimate` | `Rp209.199.536,05`; `above_estimate` | 18,08 ms | **PASS** |
| `BB-08` | Validasi Negatif | `POST /predict` | `brand='Ferrari'` | HTTP `422`; `UNSUPPORTED_CATEGORY` | HTTP `422`; `UNSUPPORTED_CATEGORY` | 4,40 ms | **PASS** |
| `BB-09` | Validasi Negatif | `POST /predict` | `Toyota` + `BR-V E 1.5` (Honda) | HTTP `422`; `INVALID_BRAND_MODEL` | HTTP `422`; `INVALID_BRAND_MODEL` | 3,89 ms | **PASS** |
| `BB-10` | Validasi Negatif | `POST /predict` | `production_year=1800`, `mileage=-10` | HTTP `422`; `VALIDATION_ERROR` | HTTP `422`; `VALIDATION_ERROR` (`2` detail error) | 3,62 ms | **PASS** |
| `BB-11` | Validasi Negatif | `POST /predict` | Tambah field asing `fuel_type='Bensin'` | HTTP `422`; `VALIDATION_ERROR` | HTTP `422`; `VALIDATION_ERROR` | 1,99 ms | **PASS** |
| `BB-12` | Boundary | `POST /predict` | `production_year=2025`, `mileage=300000` | HTTP `200` + peringatan ekstrapolasi | `Rp232.949.011,10`; `3` peringatan ekstrapolasi | 18,60 ms | **PASS** |
| `BB-13` | Benchmark | `POST /predict/benchmark` | `Toyota AVANZA G 1.3` 2019, `bins=10` | Pembanding `> 0`, median, `10` bin | `count=9`; `median=Rp177.000.000`; `10` bin | 63,11 ms | **PASS** |
| `BB-14` | Boundary | `POST /predict/benchmark` | `Toyota AVANZA G 1.3` tahun `1995` | `count=0`, `median=None`, warning | `count=0`; `median=None`; `1` warning | 14,69 ms | **PASS** |
| `BB-15` | Fitur Inti | `POST /compare` | 2 kendaraan dengan `offered_price` | HTTP `200`; `2` mobil & indeks peringkat | `cars=2`; `highest_idx=0` | 24,78 ms | **PASS** |
| `BB-16` | Fitur Inti | `POST /simulate` | Baseline `AYLA R 1.2` + `2` skenario | HTTP `200`; baseline + `2` skenario | `baseline=Rp92.493.519,69`; `scenarios=2` | 30,67 ms | **PASS** |
| `BB-17` | Eksplorasi Data | `GET /cars*` | Filter `Toyota`, detail ID, & ID `999999` | List `200`, Detail `200`, Missing `404` | `list=200 (total=171)`; `detail=200`; `missing=404` | 69,00 ms | **PASS** |
| `BB-18` | Analitik Pasar | `GET /analytics/*` | `summary`, `distributions`, `relationships` | Ketiganya HTTP `200` | `codes=(200,200,200)`; `total_cars=609` | 63,41 ms | **PASS** |
| `BB-19` | Persistensi DB | `GET /predictions/history*` | Verifikasi kode `BB-06` tersimpan di MySQL | List & detail `200`; kode cocok | `list=200 (total=34)`; `detail=200`; `code_match=True` | 46,57 ms | **PASS** |
| `BB-20` | Model & Boundary | `GET /dataset*`, `/model*`, & batch `51` | 5 endpoint info/eval + batch `51` item | 5 GET `200`; batch `51` ditolak `422` | `GETs=200`; `dict_rows=20`; `batch_51=422` | 35,18 ms | **PASS** |

### 6.2 Verifikasi Konsistensi Model `.pkl` vs Notebook

| Sampel Uji (`model_metadata.json`) | Prediksi Notebook (IDR) | Prediksi API `.pkl` (IDR) | Selisih Absolut (IDR) |
|---|---:|---:|---:|
| Daihatsu AYLA R 1.2 (2017) | 92.493.519,69 | 92.493.519,69 | `0,0000000000` |
| Daihatsu AYLA R DLX 1.2 (2019) | 105.657.678,40 | 105.657.678,40 | `0,0000000000` |
| Honda BRIO RS 1.2 (2020) | 180.675.730,80 | 180.675.730,80 | `0,0000000000` |
| Mitsubishi XPANDER ULTIMATE 1.5 (2018) | 206.487.254,52 | 206.487.254,52 | `0,0000000000` |
| Toyota RUSH S TRD SPORTIVO 1.5 (2018) | 220.178.861,14 | 220.178.861,14 | `0,0000000000` |

### 6.3 Visualisasi Hasil Pengujian

![Ringkasan Hasil Black-Box](visualisasi/01_ringkasan_hasil_blackbox.png)

![Konsistensi PKL vs Notebook](visualisasi/02_konsistensi_pkl_vs_notebook.png)

![Profil Latensi Endpoint API](visualisasi/03_latensi_endpoint_api.png)

---

## 7. Pemeriksaan Kerapian Antarmuka (UI/UX) & Build Frontend

1. **Verifikasi Tipe & Build:**
   - `npm run check` (`svelte-kit sync && svelte-check --tsconfig ./tsconfig.json`): **`0 errors and 0 warnings`**.
   - `npm run build` (`vite build`): berhasil mengompilasi `5.503` modul menjadi output statis di `app/frontend/build/`.
2. **Audit Komponen & Tampilan Visual:**
   - Inspeksi pada `app/frontend/test-results/` (`dashboard-desktop.png`, `dashboard-mobile.png`, `dashboard-mobile-dark.png`) memperlihatkan tata letak rapi tanpa *overlap* maupun *horizontal overflow* di desktop (`1280px`) dan mobile (`390px`), baik pada *light mode* maupun *dark mode*.
   - `AppShell.svelte` menampilkan navigasi 7 menu utama secara konsisten beserta indikator status live (`Terhubung`).
   - `VehicleForm.svelte` menerapkan pengelompokan field (`Identitas`, `Pemakaian`, `Perlengkapan`, `Informasi Penawaran`), menyaring `model` berdasarkan `brand`, mereset `model` saat `brand` berubah, menyediakan tombol *Gunakan Contoh*, dan menampilkan validasi inline.
   - `HistoricalBenchmark.svelte` menampilkan statistik pembanding (minimum, maksimum, rata-rata, median), persentil empiris, serta grafik ECharts (histogram dengan garis marker estimasi/median/penawaran & tab scatter jarak tempuh–harga).

---

## 8. Audit & Penyusunan Dokumentasi Teknis

Audit dilakukan terhadap seluruh dokumen yang ada maupun yang direferensikan oleh proyek (`qa_documentation/hasil_pengujian/audit_dokumentasi_dan_ui.csv`):

| Dokumen | Status di Root | Temuan & Tindak Lanjut Peran QA Documentation |
|---|---|---|
| `README.md` | **Ada** (`12.2` KB+) | Lengkap memuat 10 fitur, CRISP-DM, metrik evaluasi, instalasi, 19 endpoint, dan contoh JSON. |
| `app/frontend/README.md` | **Ada** | Lengkap memuat arsitektur Svelte 5, pemetaan 9 halaman ke 19 endpoint, dan batasan akademik. |
| `notebook/analisis_crisp_dm.ipynb` | **Ada** | 29 sel Markdown & 25 sel Code tereksekusi; catatan audit rumusan masalah telah didokumentasikan di `inung.md`. |
| `docs/DATABASE_DESIGN.md` | **Belum Ada di Root** | Direferensikan oleh `README.md`, namun folder `docs/` belum dibuat. **Solusi:** Disusun versi lengkap terverifikasi kode aktual di `qa_documentation/dokumentasi_teknis/DATABASE_DESIGN.md`. |
| `docs/FRONTEND_INTEGRATION.md` | **Belum Ada di Root** | Direferensikan oleh `README.md` dan notebook, namun belum tersedia di `docs/`. **Solusi:** Disusun kontrak lengkap 19 endpoint & error envelope di `qa_documentation/dokumentasi_teknis/FRONTEND_INTEGRATION.md`. |

---

## 9. Keterbatasan Pengujian & Cara Reproduksi

### 9.1 Keterbatasan
- Otomasi klik langsung pada browser Chrome via Chrome DevTools MCP tidak dapat dijalankan karena Chrome lokal tidak sedang aktif dalam mode *remote debugging* (`DevToolsActivePort` tidak tersedia). Verifikasi UI/UX dilakukan melalui build check, penelaahan kode komponen Svelte, server HTTP `localhost:5173`, dan tangkapan layar pada `app/frontend/test-results/`.
- Pengujian API menghasilkan penambahan baris riwayat prediksi baru (`BB-05`, `BB-06`, `BB-07`, `BB-12`) pada tabel `prediction_histories` sebagai bukti nyata persistensi transaksi database.

### 9.2 Reproduksi Pengujian (Satu Perintah)
Pastikan MySQL (`3306`), backend FastAPI (`5001`), dan frontend Vite (`5173`) sedang berjalan, lalu jalankan dari root repositori:

```powershell
.\.venv\Scripts\python.exe qa_documentation/jalankan_blackbox_qa.py
```

Perintah tersebut akan mengeksekusi ulang seluruh 20 skenario black-box, mengaudit dokumentasi & file UI, serta memperbarui seluruh file pada `qa_documentation/hasil_pengujian/` dan `qa_documentation/visualisasi/`.
