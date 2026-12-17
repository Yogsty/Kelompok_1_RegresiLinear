# Laporan Evaluasi Model AutoValue — Kontribusi Individual Tahap 2

## 1. Identitas penanggung jawab

| Item | Keterangan |
|---|---|
| Nama | Tarisha Ramadhanty |
| NIM | 2023520053 |
| Kelompok | 1 |
| Mata kuliah | Data Science |
| Peran | Machine Learning Evaluation Analyst |
| Proyek | AutoValue — Implementasi Multiple Linear Regression pada Sistem Valuasi dan Analisis Harga Mobil Bekas di Indonesia Berbasis Web Menggunakan Metodologi CRISP-DM |
| Algoritma | Multiple Linear Regression (`LinearRegression`) |
| Metodologi | CRISP-DM |
| Tahap tanggung jawab | Evaluation |

Laporan ini adalah hasil **evaluasi lanjutan (Tahap 2)** yang dikerjakan secara individual oleh penanggung jawab di atas. Laporan ini **tidak** mengklaim seluruh evaluasi awal proyek sebagai karya individual; pembedaan antara hasil kerja kelompok sebelumnya dan pekerjaan baru Tahap 2 ditegaskan pada Bagian 4 dan di setiap tabel melalui label sumber.

## 2. Latar belakang evaluasi model

AutoValue menghasilkan estimasi titik harga penawaran mobil bekas dalam Rupiah. Pada tahap awal proyek, kelompok telah membangun notebook CRISP-DM, melatih pipeline Multiple Linear Regression, mengekspor artefak model, serta menyajikan metrik *training*, *testing*, *baseline*, *cross-validation*, dan grafik residual melalui notebook, JSON, API, dan frontend (hasil audit Tahap 1 terdapat pada `AUDIT_EVALUASI_MODEL_TARISHA.md`).

Evaluasi awal tersebut sudah tersusun baik, tetapi masih menyisakan pertanyaan yang penting untuk dipertanggungjawabkan dalam laporan dan presentasi tugas akhir:

1. Dapatkah angka metrik *testing* direproduksi secara independen dari pasangan actual–predicted yang tersimpan?
2. Seberapa besar kesenjangan *training–testing* dalam persen, dan seberapa stabil performa antar-fold *cross-validation*?
3. Berapa performa observasi *testing* yang **tidak** didukung API, terpisah dari observasi yang didukung?
4. Bagaimana pola error menurut merek, segmen harga, transmisi, dan status dukungan API — dengan jumlah observasi setiap kelompok ikut dilaporkan?
5. Seberapa besar pengaruh beberapa error ekstrem terhadap RMSE *testing*?
6. Seberapa lebar ketidakpastian metrik *testing* sebagai akibat sampel hanya 122 observasi?

Pertanyaan-pertanyaan itulah yang dijawab oleh pekerjaan Tahap 2 ini, tanpa melatih ulang model dan tanpa mengubah artefak proyek mana pun.

## 3. Tujuan evaluasi

Evaluasi Tahap 2 bertujuan untuk:

1. **Memverifikasi** R², MAE, dan RMSE *testing* dengan menghitung ulang dari seluruh pasangan actual–predicted yang tersimpan, dan membandingkannya dengan artefak asli menggunakan toleransi numerik yang eksplisit.
2. **Menganalisis generalisasi** model melalui perbandingan *training–testing–baseline* dan variasi antar-fold *cross-validation* yang tersimpan.
3. **Memecah evaluasi ke dalam tiga kelompok cakupan**: seluruh *testing set* (122), yang didukung API (100), dan yang tidak didukung API (22), dengan pemetaan observasi yang dapat dibuktikan.
4. **Menganalisis pola error** berdasarkan merek, tercile harga aktual, jenis transmisi, dan status dukungan API, selalu disertai jumlah observasi dan penanda kelompok bukti terbatas.
5. **Mengidentifikasi error ekstrem** serta mengukur sensitivitas MAE/RMSE apabila error terbesar dikeluarkan satu per satu dalam perhitungan (analisis sensitivitas, bukan metrik baru).
6. **Mengestimasi ketidakpastian metrik *testing*** dengan *bootstrap* persentil 95% (2.000 replikasi, seed 42) yang bersifat kondisional.

## 4. Ruang lingkup kontribusi

### 4.1 Yang dikerjakan kelompok sebelumnya (bukan kontribusi individual Tahap 2)

- Notebook utama `notebook/analisis_crisp_dm.ipynb` beserta seluruh perhitungan awalnya.
- Pelatihan pipeline, pemilihan konfigurasi `basic`/`extended`, dan ekspor `model/model_kelompok.pkl`, `model/evaluation_metrics.json`, `model/model_metadata.json`.
- Dataset bersih `dataset/processed/data_bersih.csv`, backend FastAPI, database, dan frontend.
- Angka *training*, *testing*, *baseline*, fold *cross-validation*, koefisien, rank matriks, dan grafik evaluasi awal yang tersimpan di artefak.

### 4.2 Yang merupakan kontribusi baru Tarisha pada Tahap 2

Seluruh pekerjaan berikut adalah file baru di dalam folder `evaluation/` dan dapat direproduksi dengan satu perintah (Bagian 16):

| Kontribusi baru | Wujud |
|---|---|
| Script verifikasi *read-only* dari artefak tersimpan | `evaluation/verifikasi_metrik_tersimpan.py` |
| Verifikasi hitung-ulang 26 pemeriksaan numerik | `evaluation/hasil_verifikasi/ringkasan_verifikasi.json` dan `.md` |
| Pemecahan metrik subset tidak didukung API (22 observasi) yang sebelumnya belum tersedia terpisah | Bagian 8 laporan ini; `ringkasan_verifikasi.json` blok `cakupan_api_per_kelompok` |
| Tabel error per kelompok dengan n, median \|error\|, dan rata-rata residual | `evaluation/hasil_verifikasi/tabel_error_per_grup.csv` |
| Tabel error ekstrem teridentifikasi + kontribusi *squared error* | `evaluation/hasil_verifikasi/tabel_error_ekstrem.csv` |
| Analisis sensitivitas pengeluaran error terbesar | Bagian 11; `ringkasan_verifikasi.json` |
| *Bootstrap* kondisional B = 2.000, seed 42 | Bagian 12; `ringkasan_verifikasi.json` blok `bootstrap` |
| Enam grafik hasil analisis Tahap 2 | `evaluation/visualisasi/01`–`06` |
| Laporan ini dan ringkasan implementasi | `evaluation/LAPORAN_EVALUASI_MODEL.md`, `evaluation/HASIL_IMPLEMENTASI_TARISHA.md` |

Tidak ada notebook yang dijalankan ulang, tidak ada model yang dilatih ulang, PKL tidak dimuat untuk prediksi baru, dan tidak ada file proyek asli yang diubah (bukti hash pada Bagian 16 dan dokumen `HASIL_IMPLEMENTASI_TARISHA.md`).

## 5. Metodologi evaluasi

### 5.1 Sumber data (hanya dibaca, tidak diubah)

| Sumber | Peran dalam script verifikasi |
|---|---|
| `model/evaluation_metrics.json` | Pasangan actual–predicted *testing* tersimpan (122), metrik asli, fold CV tersimpan, histogram residual, kuantil \|error\|, korelasi \|residual\|–fitted |
| `model/model_metadata.json` | Dimensi *training/testing*, daftar `train_hashes`/`test_hashes` reproduksi, `supported_categories` dan `brand_models` untuk *cross-check* aturan dukungan, batasan model |
| `dataset/processed/data_bersih.csv` | Identitas observasi per `source_record_hash` (merek, model, tahun, kilometer, transmisi, lokasi, kelompok kendaraan) |

SHA-256 ketiga file sumber **sebelum** implementasi Tahap 2 dicatat pada audit pra-implementasi dan dihitung ulang oleh script setiap kali dijalankan (tersimpan di `ringkasan_verifikasi.json` blok `sumber_data`); SHA-256 **sesudah** implementasi diverifikasi sama pada Bagian 16.

### 5.2 Definisi dan toleransi

- **Residual** = harga aktual − harga prediksi. Residual positif berarti estimasi terlalu rendah; negatif berarti terlalu tinggi.
- **R²** = 1 − SSE/SST dengan SST terhadap rata-rata harga aktual himpunan yang dinilai. R² mengukur proporsi variasi target yang dijelaskan relatif terhadap rata-rata tersebut; **R² bukan persentase akurasi**.
- **MAE** = rata-rata \|residual\| (IDR). **RMSE** = akar rata-rata residual kuadrat (IDR).
- **Toleransi verifikasi:** R² — absolut 10⁻⁹ dan relatif 10⁻⁹; MAE/RMSE — absolut Rp0,0001 dan relatif 10⁻⁹. Pemeriksaan dinyatakan **PASS** bila selisih ≤ toleransi absolut *atau* ≤ toleransi relatif × \|nilai artefak\|. Jumlah observasi memakai toleransi nol (harus sama persis).
- **Kuantil** dihitung dengan interpolasi linear pada posisi q×(n−1) (setara metode default NumPy). **Standar deviasi CV** yang diverifikasi adalah standar deviasi populasi (ddof = 0), sesuai `values.std()` pada notebook.
- **Kelompok bukti terbatas:** kelompok dengan n < 5. R² tidak dilaporkan untuk kelompok demikian, dan kelompok tersebut tidak diberi peringkat performa. Sebaliknya, kelompok dengan n ≥ 5 pada laporan ini hanya dinyatakan **memenuhi ambang pelaporan awal script** — memenuhi ambang tersebut **bukan** pernyataan bahwa kelompok tersebut otomatis memiliki kecukupan statistik. Kecukupan pembacaan tetap bergantung pada n aktual, variasi harga di dalam kelompok, distribusi error, dan apakah kelompok didominasi observasi ekstrem.

### 5.3 Pemetaan observasi untuk analisis cakupan API (Bagian 8)

Pemetaan pasangan prediksi ke identitas kendaraan dilakukan **hanya** melalui `source_record_hash`:

1. Setiap baris `visualization.actual_vs_predicted` pada JSON memuat `source_record_hash`.
2. `data_bersih.csv` memuat kolom `source_record_hash` yang unik per baris.
3. Metadata memuat `reproducibility.test_hashes` (122) dan `train_hashes` (487).

Pemetaan dinyatakan terverifikasi hanya bila: tidak ada hash ganda di CSV; himpunan hash pasangan **persis sama** dengan himpunan `test_hashes`; semua hash ditemukan di CSV; dan harga aktual pada pasangan sama dengan kolom `price` CSV untuk hash yang sama. Urutan baris CSV tidak pernah diasumsikan sama dengan urutan pasangan, dan harga aktual tidak dipakai sebagai kunci gabungan (beberapa observasi dapat berharga sama).

Aturan status dukungan mengikuti implementasi asli:

- pada notebook (Cell [37]): observasi didukung bila seluruh kategori (`brand`, `model`, `transmission`, `location`) dikenal pada *training* **dan** `model` termasuk model *training* untuk `brand` observasi tersebut;
- pada API (`app/services/ml_service.py`, fungsi `validate`): kategori string harus ada pada opsi *training* dan kombinasi merek–model harus didukung *training*; nilai numerik di luar rentang *training* hanya memicu peringatan.

Script menurunkan himpunan *training* dari `train_hashes` yang digabungkan ke CSV, lalu melakukan *cross-check* terhadap `supported_categories` + `brand_models` pada metadata. Hasil kedua sumber harus disepakati; ketidaksepakatan dilaporkan, bukan dipaksakan.

### 5.4 Bootstrap (Bagian 12)

*Percentile bootstrap* dengan B = 2.000, seed 42, tingkat kepercayaan 95% diterapkan pada pasangan *testing*. Unit *resampling* adalah kelompok `vehicle_group` bila pemetaan terverifikasi. Setelah pemetaan berhasil, ditemukan 122 kelompok *testing* yang masing-masing berukuran satu observasi, sehingga *resampling* kelompok secara matematis setara dengan *resampling* per observasi; fakta ini dilaporkan apa adanya. Replikasi yang R²-nya tidak terdefinisi (varians harga aktual sampel = 0) dikeluarkan dari distribusi R² dan jumlahnya dilaporkan.

### 5.5 Perangkat lunak

Python 3.13.15; perhitungan memakai pustaka standar Python (`json`, `csv`, `math`, `random`, `statistics`); visualisasi memakai Matplotlib 3.11.2 yang sudah tersedia — tidak ada instalasi dependensi baru.

## 6. Verifikasi metrik model

Script menghitung ulang seluruh metrik *testing* dari 122 pasangan tersimpan dan membandingkannya dengan artefak asli. Hasilnya: **26 pemeriksaan PASS, 0 FAIL**.

### 6.1 Metrik testing: hitung ulang vs artefak asli

| Metrik | Hitung ulang script ini | Artefak asli (`evaluation_metrics.json`, blok `test`) | Status |
|---|---:|---:|---|
| R² | 0,6595711366 | 0,6595711366 | PASS |
| MAE (Rp) | 19.863.289,83 | 19.863.289,83 | PASS |
| RMSE (Rp) | 40.643.272,23 | 40.643.272,23 | PASS |
| n observasi | 122 | 122 | PASS |

### 6.2 Rincian 26 pemeriksaan

| Kelompok pemeriksaan | Isi | Hasil |
|---|---|---|
| Metrik *testing* | R², MAE, RMSE hitung ulang | 3 PASS |
| Jumlah observasi | 122 pasangan, total histogram residual 122, prediksi nonpositif 0 | PASS |
| Diagnostik tersimpan | Kuantil \|error\| 0,50 / 0,90 / 0,95; korelasi \|residual\|–fitted | PASS |
| Aritmetika CV tersimpan | Mean dan std R²/MAE/RMSE untuk `basic` dan `extended` (12 pemeriksaan) | PASS |
| Cakupan API | n didukung = 100 dan metrik subset didukung (R²/MAE/RMSE) | PASS |

**Interpretasi.** Angka evaluasi utama proyek **dapat direproduksi persis** dari pasangan tersimpan dengan kesalahan pembulatan di bawah toleransi yang ditetapkan. Dengan demikian, untuk keperluan laporan, angka *testing* pada Bagian 7 boleh dikutip sebagai angka proyek, dan proses reproduksi ini (`evaluation/verifikasi_metrik_tersimpan.py`) adalah bukti kerja verifikasi Tarisha.

**Batas kesimpulan.** Verifikasi ini membuktikan konsistensi aritmetika *pasangan tersimpan → metrik*. Verifikasi ini **tidak** membuktikan ulang proses pelatihan (yang memerlukan data *training* dan *fitting*), dan tidak memuat PKL. Metrik *training*, *baseline*, koefisien, rank, dan *condition number* dikutip dari artefak asli dan tidak dihitung ulang oleh script ini.

## 7. Analisis generalisasi

### 7.1 Perbandingan training, testing, baseline

Angka berikut adalah metrik asli proyek; persentase adalah aritmetika turunan oleh script Tahap 2.

| Evaluasi | n | R² | MAE (Rp) | RMSE (Rp) |
|---|---:|---:|---:|---:|
| Training | 487 | 0,882348 | 12.191.521,61 | 22.609.854,65 |
| Testing | 122 | 0,659571 | 19.863.289,83 | 40.643.272,23 |
| Baseline (rata-rata training) | 122 | −0,024753 | 50.600.338,30 | 70.515.578,70 |

Turunan aritmetika Tahap 2:

- Selisih R² training − testing = **0,222777**.
- MAE *testing* **62,93% lebih tinggi** daripada *training*; RMSE *testing* **79,76% lebih tinggi**.
- Terhadap *baseline*, MAE *testing* **60,74% lebih rendah** dan RMSE *testing* **42,36% lebih rendah**.

### 7.2 Variasi antar-fold cross-validation (tersimpan)

| Konfigurasi | Mean R² | Rentang R² fold | Mean RMSE (Rp) | Std RMSE (Rp) | CV RMSE (std/mean) | Fold terburuk |
|---|---:|---|---:|---:|---:|---|
| `basic` | 0,267893 | 0,2131–0,3523 | 55.610.521,80 | 4.044.955,05 | 7,27% | R² terendah fold 4; RMSE tertinggi fold 2 |
| `extended` (terpilih) | 0,546212 | 0,2240–0,6777 | 43.400.569,40 | 8.235.143,86 | 18,97% | R² terendah dan RMSE tertinggi sama-sama fold 3 |

### 7.3 Grafik 01 — Perbandingan metrik training, testing, baseline

![Perbandingan metrik](visualisasi/01_perbandingan_metrik.png)

- **Apa yang ditampilkan:** panel kiri R² ketiga evaluasi (sumbu mencakup nilai negatif *baseline*); panel kanan MAE dan RMSE dalam juta Rupiah pada skala yang sama. R² sengaja dipisahkan dari MAE/RMSE karena skala pengukurannya berbeda. Jumlah observasi dicantumkan (487/122/122).
- **Hasil yang ditemukan:** R² turun dari 0,8823 (*training*) ke 0,6596 (*testing*), sementara *baseline* berada di −0,0248. MAE naik dari Rp12,2 jt ke Rp19,9 jt dan RMSE dari Rp22,6 jt ke Rp40,6 jt; keduanya tetap jauh di bawah *baseline* (Rp50,6 jt / Rp70,5 jt).
- **Interpretasi:** model menggeneralisasi lebih buruk pada data tersisih dibanding data *fitting*, tetapi masih memberikan perbaikan substansial atas tebakan rata-rata. Pola ini disebut **kesenjangan generalisasi (*train–test gap*)**.
- **Batas kesimpulan:** kesenjangan ini **tidak** dengan sendirinya membuktikan penyebab tunggal apa pun. *Testing* memuat varian tak dikenal dan error ekstrem (Bagian 8 dan 10), dan fold CV `extended` sendiri sangat bervariasi (R² 0,224–0,678). Oleh karena itu laporan menyebutnya sebagai indikasi gap generalisasi dengan kandidat faktor, bukan vonis definitif.

## 8. Analisis cakupan API

### 8.1 Verifikasi pemetaan

Pemetaan berbasis `source_record_hash` **terverifikasi penuh**: himpunan 122 hash pada pasangan prediksi persis sama dengan `test_hashes` pada metadata dan dengan baris yang ditemukan pada `data_bersih.csv`; tidak ada ketidakcocokan harga CSV–pasangan; tidak ada hash ganda pada CSV. Seluruh analisis yang membutuhkan identitas observasi karenanya dapat dilakukan. Kedua penerapan aturan dukungan (dari `train_hashes`+CSV dan dari metadata) **disepakati pada 122 dari 122 observasi**, dan jumlah hasil hitung-ulang cocok dengan artefak: seluruh *testing* 122, didukung API 100, tidak didukung 22.

### 8.2 Metrik per kelompok cakupan (kontribusi Tahap 2)

Kelompok “seluruh *testing*” dan “didukung API” terverifikasi cocok dengan artefak asli. Kelompok **“tidak didukung API” adalah pemecahan baru Tahap 2** yang sebelumnya belum tersedia sebagai metrik terpisah.

| Kelompok | n | R² | MAE (Rp) | RMSE (Rp) | Median \|error\| (Rp) |
|---|---:|---:|---:|---:|---:|
| Seluruh testing (**metrik utama**) | 122 | 0,659571 | 19.863.289,83 | 40.643.272,23 | 8.745.009,64 |
| Didukung API | 100 | 0,756504 | 15.110.535,10 | 29.597.531,41 | 6.880.681,59 |
| **Tidak didukung API (baru)** | **22** | **0,506316** | **41.466.720,44** | **71.961.932,47** | **25.370.888,06** |

Ke-22 observasi ini memuat 20 nama varian yang tidak muncul pada *training* (daftar varian ada pada `evaluation_metrics.json` blok `test_only_categories`); API menolak kategori/kombinasi di luar *training* dengan HTTP 422, sedangkan evaluasi offline tetap memprediksinya melalui penanganan kategori tak dikenal pada encoder.

### 8.3 Grafik 02 — Evaluasi cakupan API

![Evaluasi cakupan API](visualisasi/02_evaluasi_cakupan_api.png)

- **Apa yang ditampilkan:** komposisi *test set* (100 didukung + 22 tidak), R² per kelompok cakupan, dan MAE/RMSE per kelompok dalam juta Rupiah, masing-masing dengan n.
- **Hasil yang ditemukan:** observasi yang tidak didukung API mempunyai error yang jauh lebih besar (MAE ±Rp41,5 jt; RMSE ±Rp72,0 jt; median |error| ±Rp25,4 jt) dibanding yang didukung (MAE Rp15,1 jt; RMSE Rp29,6 jt). R² subset tidak-terdukung hanya 0,5063.
- **Interpretasi:** sebagian keterbatasan performa *testing* secara keseluruhan berasal dari observasi di luar jangkauan kategori *training*. Ini membenarkan pemisahan pelaporan yang sudah dilakukan proyek, dan kini besarnya dapat dinyatakan secara kuantitatif.
- **Batas kesimpulan:** metrik subset didukung **tidak** menggantikan metrik utama seluruh 122 observasi. Kelompok tidak-terdukung bukan populasi yang dilayani API saat ini; angka-angkanya menjelaskan perilaku offline terhadap varian baru, bukan performa layanan.

## 9. Analisis error berdasarkan kelompok

Rincian lengkap (termasuk rata-rata residual dan status bukti) ada pada `evaluation/hasil_verifikasi/tabel_error_per_grup.csv`. R² kelompok hanya dilaporkan bila n ≥ 5 dan varians harga aktual tidak nol. Label “memenuhi ambang pelaporan” pada tabel di bawah berarti kelompok tersebut memenuhi ambang awal pelaporan R² pada script (n ≥ 5); label itu **bukan** pernyataan kecukupan statistik otomatis — n aktual dan dominasi error ekstrem tetap harus dibaca pada setiap baris. **R² dalam segmen harga yang sempit tidak dapat dibandingkan secara setara dengan R² keseluruhan**, karena penyebutnya (variasi harga di dalam segmen) jauh lebih kecil; untuk segmen, MAE/RMSE/median |error| adalah pembacaan yang utama.

### 9.1 Per merek

| Merek | n | R² | MAE (Rp) | RMSE (Rp) | Median \|error\| | Status bukti |
|---|---:|---:|---:|---:|---|---|
| Daihatsu | 23 | 0,6727 | 16.298.917,79 | 23.616.925,68 | Rp11,16 jt | memenuhi ambang pelaporan* |
| Honda | 31 | 0,8793 | 12.217.908,78 | 18.896.864,16 | Rp6,19 jt | memenuhi ambang pelaporan* |
| Mitsubishi | 16 | 0,4637 | 18.417.960,78 | 45.057.450,75 | Rp4,37 jt | memenuhi ambang pelaporan*, didorong error ekstrem |
| Nissan | 6 | 0,7412 | 9.046.404,11 | 12.746.143,17 | Rp6,81 jt | memenuhi ambang pelaporan*, tetap kecil |
| Suzuki | 9 | 0,5214 | 12.775.757,52 | 18.057.768,35 | Rp6,55 jt | memenuhi ambang pelaporan* |
| Toyota | 28 | 0,4791 | 34.729.222,61 | 68.586.282,63 | Rp10,78 jt | memenuhi ambang pelaporan*, didorong error ekstrem |
| Datsun | 1 | — | 3.854.133,07 | 3.854.133,07 | Rp3,85 jt | **bukti terbatas** |
| Hyundai | 1 | — | 61.471.959,88 | 61.471.959,88 | Rp61,47 jt | **bukti terbatas** |
| Mazda | 3 | — | 15.989.577,38 | 24.472.775,72 | Rp5,52 jt | **bukti terbatas** |
| Wuling | 4 | — | 30.007.601,35 | 31.359.267,84 | Rp28,07 jt | **bukti terbatas** |

\* “Memenuhi ambang pelaporan” hanya berarti n ≥ 5 sehingga R² boleh dilaporkan oleh script. Label ini bukan jaminan kecukupan statistik; misalnya Nissan tetap hanya n = 6 dan Mitsubishi/Toyota tetap didominasi error ekstrem.

#### Grafik 03 — Error per merek

![Error per merek](visualisasi/03_error_per_merek.png)

- **Apa yang ditampilkan:** MAE dan RMSE per merek (juta Rupiah) serta median |error| sebagai penanda, hanya untuk merek dengan n ≥ 5 — sesuai himpunan yang sama dengan artefak asli. n dicantumkan pada setiap label merek.
- **Hasil yang ditemukan:** Toyota mempunyai MAE/RMSE terbesar di antara merek yang memenuhi ambang pelaporan n ≥ 5 (Rp34,7 jt / Rp68,6 jt), tetapi median |error|-nya (±Rp10,8 jt) jauh lebih kecil daripada RMSE-nya — pola error ekstrem pada sebagian kecil observasi. Mitsubishi menunjukkan pola serupa secara lebih tajam (median ±Rp4,4 jt, RMSE Rp45,1 jt). Honda relatif seimbang dengan R² tertinggi di antara keenam merek ini (0,8793, n = 31).
- **Interpretasi:** perbedaan antarmerek pada *testing* sangat dipengaruhi beberapa observasi ekstrem (Bagian 10), bukan sekadar perbedaan error tipikal. Median |error| memberi gambaran “error tipikal” yang jauh lebih stabil daripada RMSE untuk kelompok-kelompok tersebut.
- **Batas kesimpulan:** Nissan hanya n = 6 dan Suzuki n = 9 sehingga urutan antarmerek tidak boleh dibaca sebagai peringkat mutu yang kokoh. Empat merek bukti terbatas tidak ditampilkan pada grafik dan tidak dinilai performanya.

### 9.2 Per segmen harga aktual (tercile testing)

Batas tercile (kuantil 1/3 dan 2/3 harga aktual *testing*, interpolasi linear) adalah **≤ Rp158.000.000**, **Rp158.000.000–Rp210.000.000**, dan **> Rp210.000.000**, dengan n berturut-turut **42, 40, 40** (seluruhnya 122).

| Segmen | Batas harga aktual | n | R² dalam segmen | MAE (Rp) | RMSE (Rp) | Median \|error\| | Rata-rata residual |
|---|---|---:|---:|---:|---:|---:|---:|
| Tercile bawah | ≤ Rp158 jt | 42 | −0,7787 | 15.655.496,35 | 27.673.745,54 | 7.950.469,40 | −5.750.992,54 |
| Tercile tengah | > Rp158 jt s.d. ≤ Rp210 jt | 40 | 0,0732 | 12.428.549,77 | 16.727.370,93 | 8.466.823,75 | −428.395,94 |
| Tercile atas | > Rp210 jt | 40 | 0,1307 | 31.716.213,05 | 62.883.126,29 | 10.225.163,18 | 20.392.640,61 |

#### Grafik 04 — Error per segmen harga

![Error per segmen harga](visualisasi/04_error_per_segmen_harga.png)

- **Apa yang ditampilkan:** R² dalam segmen (panel kiri, terpisah) dan MAE/RMSE/median |error| (panel kanan) untuk tiga tercile harga aktual, dengan batas segmen dan n pada label.
- **Hasil yang ditemukan:** segmen atas mempunyai MAE/RMSE terbesar (±Rp31,7 jt / ±Rp62,9 jt) dan rata-rata residual positif terbesar (±Rp20,39 jt), artinya harga aktual cenderung lebih tinggi daripada estimasi pada segmen ini. Segmen tengah paling kecil errornya. Median |error| ketiga segmen relatif berdekatan (±Rp8–10 jt), jauh lebih kecil daripada RMSE segmen atas.
- **Interpretasi:** dalam **kesalahan absolut dalam Rupiah** (MAE/RMSE/median |error|), kesulitan model terutama terkonsentrasi pada kendaraan berharga tinggi, dan di segmen atas model cenderung *underestimate* secara rata-rata. Sebaliknya, “error tipikal” (median) tidak berbeda dramatis antar-segmen. Karena harga kendaraan pada segmen atas memang lebih besar, kesimpulan “paling sulit” pada bagian ini **dibatasi secara khusus pada kesalahan absolut Rupiah tersebut**; laporan ini tidak mengklaim bahwa segmen atas juga memiliki kesalahan relatif (persentase terhadap harga kendaraan) yang paling besar, karena ukuran relatif semacam itu tidak dihitung pada Tahap 2.
- **Batas kesimpulan:** R² dalam tercile bawah (−0,7787) harus dibaca sangat hati-hati: dalam rentang harga yang sempit, variasi pembandingnya kecil sehingga R² segmen menjadi tidak stabil dan **tidak** berarti model “lebih buruk daripada tebakan rata-rata” dalam arti yang sama dengan R² keseluruhan. Kesimpulan segmen bertumpu pada MAE/RMSE/median absolut dalam Rupiah, bukan pada R² segmen dan bukan pada kesalahan relatif.

### 9.3 Per transmisi

| Transmisi | n | R² | MAE (Rp) | RMSE (Rp) | Median \|error\| (Rp) |
|---|---:|---:|---:|---:|---:|
| Automatic | 94 | 0,5785 | 20.869.157,32 | 44.304.780,42 | 7.571.010,64 |
| Manual | 28 | 0,7053 | 16.486.449,00 | 24.651.097,54 | 10.527.433,19 |

Automatic mempunyai MAE/RMSE lebih besar, terutama karena observasi error ekstrem sebagian besar berada pada kelompok ini, walaupun median |error|-nya lebih kecil daripada Manual. Pembacaan ini bersifat deskriptif pada *test set* ini; tidak ada klaim kausal sebab-akibat mengenai transmisi.

### 9.4 Per status dukungan API

Rincian status dukungan adalah tabel Bagian 8 (100 didukung vs 22 tidak didukung). Dari sisi error per kelompok, status tidak-terdukung mempunyai median |error| ±Rp25,37 jt — lebih dari tiga kali median kelompok didukung (±Rp6,88 jt). Ini menguatkan kesimpulan Bagian 8 bahwa cakupan kategori adalah faktor pembeda performa yang nyata pada *test set* ini.

## 10. Analisis error ekstrem

Rincian lengkap tersedia pada `evaluation/hasil_verifikasi/tabel_error_ekstrem.csv`.

### 10.1 Lima observasi dengan absolute error terbesar

| Peringkat | Kendaraan (dari pemetaan hash) | Aktual (Rp) | Prediksi (Rp) | Residual (Rp) | Status API | Kontribusi SSE |
|---|---|---:|---:|---:|---|---:|
| 1 | Toyota FORTUNER VRZ GR SPORT 2.8 (2022) | 542.000.000 | ±251,7 jt | +290,3 jt | Tidak didukung (varian baru) | 41,81% |
| 2 | Mitsubishi PAJERO SPORT DAKAR ULTIMATE 4X2 2.4 (2018) | 428.000.000 | ±266,2 jt | +161,8 jt | Didukung | 12,99% |
| 3 | Toyota KIJANG INNOVA REBORN G 2.4 (2019) | 340.000.000 | ±208,1 jt | +131,9 jt | Didukung | 8,64% |
| 4 | Toyota AGYA GR SPORT 1.2 (2022) | 154.000.000 | ±257,3 jt | −103,3 jt | Didukung | 5,29% |
| 5 | Toyota AGYA TRD SPORTIVO 1.0 (2015) | 82.000.000 | ±165,3 jt | −83,3 jt | Tidak didukung (varian baru) | 3,45% |

Lima observasi terbesar menyumbang **72,17%** dari total *squared error testing*. Tiga observasi pertama berada di segmen harga atas dan *underestimated* besar; observasi ke-4 dan ke-5 adalah *overestimate* besar pada kendaraan berharga lebih rendah. Dua dari lima observasi ekstrem berasal dari varian yang tidak didukung API.

### 10.2 Lima observasi dengan absolute error terkecil

Error terkecil berkisar puluhan ribu Rupiah (terkecil ±Rp40.718 pada Honda HR-V SE 1.5, 2018), diikuti Nissan GRAND LIVINA XV 1.5, Mitsubishi ECLIPSE CROSS ULTIMATE 1.5 (tidak didukung API), Daihatsu AYLA R 1.2, dan Mitsubishi XPANDER ULTIMATE 1.5. Keberadaan observasi tidak-terdukung di antara yang terkecil menunjukkan status dukungan bukan penentu tunggal benar/salahnya satu prediksi.

**Batas kesimpulan Bagian 10.** Tabel ekstrem berguna untuk *error analysis* — kendaraan mana, segmen apa, dan seberapa dominan pengaruhnya — tetapi satu-dua observasi ekstrem tidak boleh digeneralisasi menjadi pola kausal tanpa dukungan analisis kelompok pada Bagian 9.

## 11. Analisis sensitivitas

Mengeluarkan observasi error terbesar secara kumulatif dari perhitungan metrik (bukan dari dataset asli, bukan pelatihan ulang) memberikan gambaran kerapuhan RMSE:

| Jumlah error terbesar dikeluarkan | n tersisa | MAE (Rp) | RMSE (Rp) | R² (konteks) |
|---:|---:|---:|---:|---:|
| 0 (seluruh testing, metrik utama) | 122 | 19.863.289,83 | 40.643.272,23 | 0,6596 |
| 1 | 121 | 17.628.548,29 | 31.132.067,29 | 0,749570 |
| 2 | 120 | 16.427.052,21 | 27.551.773,28 | 0,778160 |
| 3 | 119 | 15.456.424,53 | 24.883.938,93 | 0,809582 |
| 4 | 118 | 14.712.370,53 | 23.110.729,54 | 0,836709 |
| 5 | 117 | 14.125.956,89 | 21.893.644,09 | 0,850484 |

### Grafik 05 — Sensitivitas error ekstrem

![Sensitivitas error ekstrem](visualisasi/05_sensitivitas_error_ekstrem.png)

- **Apa yang ditampilkan:** penurunan MAE dan RMSE (juta Rupiah) ketika 0 sampai 5 observasi error absolut terbesar dikeluarkan bertahap dari perhitungan.
- **Hasil yang ditemukan:** mengeluarkan satu observasi terbesar saja menurunkan RMSE dari ±Rp40,6 jt menjadi ±Rp31,1 jt; mengeluarkan lima terbesar menurunkan RMSE menjadi ±Rp21,9 jt dan MAE menjadi ±Rp14,1 jt.
- **Interpretasi:** RMSE *testing* sangat dipengaruhi oleh segelintir observasi ekstrem (konsisten dengan kontribusi SSE 72,17% pada Bagian 10). MAE bergerak lebih moderat karena tidak mengkuadratkan error.
- **Batas kesimpulan:** angka sensitivitas **bukan** metrik model yang lebih baik dan tidak boleh menggantikan metrik utama. Fungsinya adalah mengukur ketergantungan kesimpulan pada observasi ekstrem. Observasi ekstrem tidak dinyatakan “salah data”; beberapa di antaranya adalah kendaraan berharga tinggi yang sahih pada dataset namun berada di luar jangkauan representasi *training*.

## 12. Analisis ketidakpastian metrik evaluasi

*Percentile bootstrap*, B = 2.000, seed 42, tingkat kepercayaan 95%. Seluruh 2.000 replikasi valid untuk R², MAE, dan RMSE (tidak ada replikasi dengan varians harga aktual nol). Unit *resampling* adalah kelompok `vehicle_group`; karena setiap kelompok *testing* berisi satu observasi (122 kelompok), prosedur ini setara dengan *resampling* per observasi pada data ini.

| Metrik | Estimasi titik *testing* (artefak) | Interval bootstrap 95% kondisional |
|---|---:|---|
| R² | 0,659571 | [0,5282 ; 0,8245] |
| MAE | Rp19.863.289,83 | [Rp14.415.960,88 ; Rp26.683.571,06] |
| RMSE | Rp40.643.272,23 | [Rp24.458.218,95 ; Rp57.402.170,21] |

### Grafik 06 — Interval kepercayaan bootstrap kondisional

![Bootstrap confidence interval](visualisasi/06_bootstrap_confidence_interval.png)

- **Apa yang ditampilkan:** titik estimasi *testing* dan interval persentil 95% untuk R² (panel atas, skala R²) serta MAE/RMSE (panel bawah, juta Rupiah), dipisahkan karena skala berbeda.
- **Hasil yang ditemukan:** interval cukup lebar, terutama RMSE ([±Rp24,46 jt ; ±Rp57,40 jt]) dan R² ([0,5282 ; 0,8245]). Lebar ini mencerminkan pengaruh besarnya observasi ekstrem dalam *resampling*: sampel bootstrap yang memuat observasi Rp542 juta berkali-kali menghasilkan RMSE jauh lebih besar.
- **Interpretasi:** ketidakpastian sampling pada *test set* sebesar 122 observasi adalah material. Angka titik *testing* harus dilaporkan dengan kesadaran bahwa komposisi sampel yang sedikit berbeda dapat menggeser metrik secara berarti — sejalan dengan variasi antar-fold CV pada Bagian 7.
- **Batas kesimpulan:** interval ini **kondisional** terhadap model yang sudah dilatih dan sampel *testing* yang tersedia. Interval ini **bukan** *prediction interval* harga satu kendaraan, dan **tidak** mencakup ketidakpastian akibat pelatihan ulang, pemilihan *split* berbeda, kategori baru di masa depan, maupun perubahan pasar. Mengutip interval ini sebagai rentang harga kendaraan adalah kesalahan interpretasi yang harus dihindari.

## 13. Keterbatasan model

1. **Interval prediksi belum dikalibrasi.** Artefak asli mencatat `interval = null` dan `price_range = null`; sistem menghasilkan estimasi titik. *Bootstrap* pada Bagian 12 mengukur ketidakpastian *metrik*, bukan rentang harga individual.
2. **Matriks desain rank-deficient.** Rank *training* 122 dari 125 kolom dengan *condition number* ≈ 3,94×10¹⁶ (artefak asli). Koefisien individual tidak unik dan hanya dibaca sebagai asosiasi pada skala transformasi, bukan sebab-akibat — batas ini dikutip dari artefak dan tidak dihitung ulang pada Tahap 2.
3. **Kategori dan kombinasi baru di luar jangkauan.** 22/122 observasi historis *testing* tidak didukung API (Bagian 8). Performa pada kendaraan di luar representasi *training* lebih lemah (R² ±0,5063 pada kelompok tidak-terdukung).
4. **Data kecil dan miring.** 609 listing dengan 172 varian; beberapa merek hanya berobservasi tunggal pada dataset. Kelompok kecil pada Bagian 9 ditandai bukti terbatas.
5. **Tidak ada dimensi waktu dan kondisi kendaraan.** Dataset tidak memuat tanggal listing, kondisi fisik, riwayat servis, kecelakaan, atau bahan bakar; generalisasi temporal dan atribusi error berbasis kondisi **belum dapat diverifikasi**.
6. **Asumsi kilometer belum terkonfirmasi penerbit** (nilai sumber × 1.000). Ini keterbatasan interpretasi data tingkat proyek.
7. **Satu split *testing* final.** Stabilitas terhadap *split* berbeda hanya dapat diindikasikan melalui variasi fold CV dan *bootstrap* kondisional; *repeated-split* memerlukan pelatihan ulang dan berada di luar Tahap 2.
8. **Script verifikasi tidak menggantikan validasi proses.** Script ini membuktikan konsistensi artefak tersimpan; ia tidak melatih ulang, tidak memuat PKL, dan tidak memprediksi kendaraan baru.

## 14. Kesimpulan evaluasi

1. **Metrik *testing* proyek dapat direproduksi.** Seluruh 26 pemeriksaan hitung-ulang atas pasangan tersimpan lulus toleransi yang ditetapkan (R² 0,6596; MAE Rp19,86 jt; RMSE Rp40,64 jt; n = 122).
2. **Model mengungguli *baseline*, dengan kesenjangan generalisasi yang perlu dinyatakan apa adanya.** MAE/RMSE *testing* 62,93%/79,76% lebih tinggi daripada *training*, tetapi 60,74%/42,36% lebih rendah daripada *baseline*. Selisih ini dibaca sebagai gap generalisasi, bukan vonis penyebab tunggal.
3. **Cakupan API menjelaskan sebagian kesulitan *testing*.** Pemetaan hash terverifikasi penuh (122/100/22). Kelompok tidak didukung API (n = 22) mempunyai MAE ±Rp41,5 jt dan RMSE ±Rp72,0 jt — pemecahan baru Tahap 2 yang sebelumnya belum tersedia.
4. **Error tipikal jauh lebih kecil daripada error ekstrem.** Median |error| *testing* hanya ±Rp8,75 jt, sedangkan 5 observasi terbesar menyumbang 72,17% *squared error*; satu observasi terbesar saja menyumbang 41,81%.
5. **Pola kelompok bersifat deskriptif dan didorong ekstrem.** Toyota dan Mitsubishi mempunyai RMSE kelompok besar dengan median jauh lebih kecil; segmen harga atas mempunyai kesalahan absolut dalam Rupiah (MAE/RMSE) terbesar dan cenderung *underestimated* rata-rata — kesimpulan segmen atas ini dibatasi pada kesalahan absolut Rupiah dan bukan klaim kesalahan relatif terhadap harga; Automatic lebih terbebani ekstrem daripada Manual. Kelompok n < 5 tidak dinilai performanya, dan kelompok n ≥ 5 hanya dinyatakan memenuhi ambang pelaporan awal, bukan otomatis cukup secara statistik.
6. **Ketidakpastian metrik material.** Interval *bootstrap* kondisional 95%: R² [0,5282 ; 0,8245], MAE [±Rp14,42 jt ; ±Rp26,68 jt], RMSE [±Rp24,46 jt ; ±Rp57,40 jt]. Angka titik tidak boleh dibaca sebagai presisi tinggi.

## 15. Rekomendasi pengembangan

Rekomendasi berikut bersifat proposal untuk kelompok/pemilik peran terkait; rekomendasi yang memerlukan pelatihan ulang atau perubahan aplikasi **tidak** dikerjakan pada Tahap 2.

1. **Pelaporan (dapat langsung diterapkan):** selalu sajikan tiga kelompok cakupan Bagian 8 secara bersamaan; cantumkan n pada setiap tabel kelompok; gunakan median |error| di samping MAE/RMSE; sebut definisi residual dan larangan membaca R² sebagai akurasi.
2. **Display frontend (pemilik frontend):** pertimbangkan menambahkan tabel per merek dengan n, kartu kuantil |error|, daftar varian tidak-terdukung, dan catatan interval-belum-terkalibrasi yang sudah tersedia angkanya dari artefak/script Tahap 2. Tarisha menyediakan angka dan teks; implementasi antarmuka berada pada pemilik frontend.
3. **Stabilitas *split* (pemilik modeling, proposal):** jalankan beberapa `GroupShuffleSplit` dengan *seed* berbeda dan laporkan distribusi metrik *testing*, agar ketidakpastian pemilihan *split* terukur — pekerjaan ini memerlukan pelatihan pipeline berulang dan harus menghasilkan artefak versi baru bila disetujui kelompok.
4. **Interval prediksi terkalibrasi (pemilik modeling, proposal):** susun protokol kalibrasi terpisah (mis. pendekatan konformal *split* dengan cakupan aktual yang dilaporkan) untuk menggantikan `interval = null`, lengkap dengan evaluasi cakupan per segmen.
5. **Data (kelompok):** penambahan listing, terutama varian jarang dan kendaraan harga tinggi, serta konfirmasi satuan kilometer dan metadata sumber (URL, lisensi, periode) akan memperkuat generalisasi lebih jauh daripada penyesuaian metrik apa pun.
6. **Monitoring pasca-*deployment*:** catat proporsi input yang ditolak API dan yang memicu peringatan ekstrapolasi numerik, karena keduanya adalah indikator awal drift cakupan.

## 16. Bukti kontribusi individual

### 16.1 File baru yang dihasilkan Tarisha

| File | Fungsi bukti |
|---|---|
| `evaluation/verifikasi_metrik_tersimpan.py` | Script *read-only* yang dapat dijalankan ulang; hanya membaca tiga artefak sumber dan hanya menulis ke `evaluation/hasil_verifikasi/` dan `evaluation/visualisasi/` |
| `evaluation/hasil_verifikasi/ringkasan_verifikasi.json` | Seluruh angka Tahap 2 terstruktur: pemeriksaan PASS/FAIL, generalisasi, cakupan API, bootstrap, sensitivitas, keterbatasan |
| `evaluation/hasil_verifikasi/ringkasan_verifikasi.md` | Ringkasan yang dibuat otomatis oleh script dari angka yang sama |
| `evaluation/hasil_verifikasi/tabel_error_per_grup.csv` | Tabel per kelompok (merek/segmen/transmisi/status) dengan n dan status bukti |
| `evaluation/hasil_verifikasi/tabel_error_ekstrem.csv` | Sepuluh observasi ekstrem teridentifikasi dengan hash dan kendaraan |
| `evaluation/visualisasi/01_perbandingan_metrik.png` s.d. `06_bootstrap_confidence_interval.png` | Enam grafik 300 DPI dari angka Tahap 2 |
| `evaluation/LAPORAN_EVALUASI_MODEL.md` | Laporan ini |
| `evaluation/HASIL_IMPLEMENTASI_TARISHA.md` | Ringkasan implementasi untuk review dosen/pengguna |

### 16.2 Cara menjalankan ulang (macOS)

Dari root repository:

```bash
python3 evaluation/verifikasi_metrik_tersimpan.py
```

Script mencetak ringkasan PASS/FAIL dan daftar file keluaran, lalu berhenti dengan kode 0 bila seluruh pemeriksaan lulus. Script dapat diulang kapan saja: *bootstrap* memakai *seed* tetap 42 sehingga angka identik pada data sumber yang sama.

### 16.3 Verifikasi keamanan artefak

SHA-256 file sumber sebelum implementasi (dicatat pada pra-pemeriksaan Tahap 2):

| File sumber | SHA-256 sebelum |
|---|---|
| `model/evaluation_metrics.json` | `c7ba62f204c42dabef0237ae56220833d1722a3fe77bc0c7af57d0d2ca10d85a` |
| `model/model_metadata.json` | `02dad00b7b7b2d49174d05e9fab30e235766bc2e9446bb1f5114b47eb1cb90b6` |
| `dataset/processed/data_bersih.csv` | `1a6bdd3bbb1b55a7065018ac70e1e425de70a733e4137208b3a59b8ffb9aa136` |
| `model/model_kelompok.pkl` (hanya dicek hash, tidak dimuat) | `e527aa3503cf77731dca52df8c7c11a4539540776ed8650f1da474edee1eebc9` |
| `notebook/analisis_crisp_dm.ipynb` (tidak dijalankan) | `b7a764cefd6fa3f90748a4f1331f2896cc8753acfde5d9d15b488f3a50336e25` |

SHA-256 sesudah implementasi harus identik; tabel sesudahnya tersedia pada `evaluation/HASIL_IMPLEMENTASI_TARISHA.md`. `git status` sesudah implementasi hanya boleh menunjukkan file baru di dalam `evaluation/` (dan file audit Tahap 1) — tidak ada modifikasi pada `app/`, `notebook/`, `model/`, `dataset/`, `database/`, maupun `README.md` utama.

### 16.4 Pernyataan batas kontribusi

Pekerjaan pada Bagian 6–12 adalah verifikasi dan analisis turunan dari artefak yang sudah ada. Script ini tidak melatih model, tidak memuat PKL, tidak mengubah angka sumber ketika terjadi ketidakcocokan (pada pelaksanaan ini tidak ada ketidakcocokan: 26 PASS, 0 FAIL), dan tidak membuat grafik untuk analisis yang gagal diverifikasi — seluruh analisis B.1–B.6 berhasil dilakukan karena pemetaan hash terverifikasi penuh.
