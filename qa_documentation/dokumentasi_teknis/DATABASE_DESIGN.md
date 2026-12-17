# Desain Database AutoValue (`autovalue_db`)

**Disusun oleh:** QA Black-Box Testing & Technical Documentation (Kelompok 1)  
**Sumber Verifikasi:** `database/init.sql`, `database/migrations/versions/0001_initial.py`, `app/models/*.py`, dan `scripts/import_dataset.py`  
**Engine & Charset:** MySQL 8.0+ / MariaDB 10.4+ (`InnoDB`, `utf8mb4`, `utf8mb4_unicode_ci`)

---

## 1. Diagram Hubungan Antar Tabel (ERD Konseptual)

```text
+-----------------------+          +---------------------------+
|     car_listings      |          |      model_versions       |
+-----------------------+          +---------------------------+
| PK id                 |          | PK id                     |
| UK source_record_hash |          | UK model_version          |
| IX brand              |          |    model_name             |
| IX model              |          |    algorithm              |
| IX production_year    |          |    dataset_checksum       |
| IX mileage            |          |    r2_score, mae, rmse    |
| IX transmission       |          |    metadata (JSON)        |
| IX location           |          | IX is_active              |
| IX price              |          +-------------+-------------+
|    source_data (JSON) |                        |
+-----------------------+                        | 1
                                                 |
                                                 | N
                                   +-------------+-------------+
                                   |   prediction_histories    |
                                   +---------------------------+
                                   | PK id                     |
                                   | UK prediction_code        |
                                   | FK model_version_id       |
                                   |    input_data (JSON)      |
                                   |    predicted_price        |
                                   |    offered_price          |
                                   |    lower_bound, upper_b.. |
                                   |    market_comparison_st.. |
                                   |    result_metadata (JSON) |
                                   | IX created_at             |
                                   +---------------------------+
```

*Catatan:* `car_listings` bersifat independen sebagai sumber data historis untuk fitur Eksplorasi Mobil (`/cars`), Analitik Pasar (`/analytics/*`), dan Benchmark Historis (`/predict/benchmark`). `prediction_histories` memiliki relasi *many-to-one* ke `model_versions` melalui `model_version_id` agar setiap prediksi selalu dapat ditelusuri ke versi model `.pkl` yang menghasilkannya.

---

## 2. Spesifikasi Tabel

### 2.1 Tabel `car_listings`
Menyimpan seluruh data listing kendaraan historis yang sudah dibersihkan (`609` baris dari `dataset/processed/data_bersih.csv`).

| Kolom | Tipe Data | Null | Key / Index | Keterangan |
|---|---|---|---|---|
| `id` | `INT` | NO | PK, Auto Increment | ID internal listing |
| `source_record_hash` | `VARCHAR(64)` | NO | `UNIQUE` | Hash SHA-256 isi baris untuk menjamin idempotensi saat impor ulang |
| `brand` | `VARCHAR(80)` | NO | `INDEX` | Merek kendaraan (13 merek unik) |
| `model` | `VARCHAR(160)` | NO | `INDEX` | Nama model beserta varian (`car name`, 172 unik) |
| `production_year` | `INT` | NO | `INDEX` | Tahun produksi (rentang terobservasi 2010–2023) |
| `mileage` | `INT` | NO | `INDEX` | Jarak tempuh dalam satuan km (`>= 0`) |
| `transmission` | `VARCHAR(40)` | NO | `INDEX` | Jenis transmisi (`Automatic` / `Manual`) |
| `location` | `VARCHAR(100)` | NO | `INDEX` | Lokasi listing (termasuk `Unknown`) |
| `price` | `DECIMAL(18,2)` | NO | `INDEX` | Harga penawaran historis dalam IDR (`> 0`) |
| `source_data` | `JSON` | NO | - | Snapshot lengkap 20 kolom bersih, `source_record_hash`, dan `vehicle_group` |
| `created_at` | `DATETIME` | NO | Default `NOW()` | Waktu pencatatan baris ke database (UTC) |

**Check Constraints:**
- `ck_car_price_positive`: `price > 0`
- `ck_car_mileage_nonnegative`: `mileage >= 0`

### 2.2 Tabel `model_versions`
Mencatat metadata, metrik evaluasi, dan status aktif dari model `.pkl` yang terdaftar di database.

| Kolom | Tipe Data | Null | Key / Index | Keterangan |
|---|---|---|---|---|
| `id` | `INT` | NO | PK, Auto Increment | ID internal versi model |
| `model_name` | `VARCHAR(80)` | NO | - | Nama model (`AutoValue`) |
| `model_version` | `VARCHAR(80)` | NO | `UNIQUE` | Versi model (`1.0.0-e527aa3503cf`) |
| `algorithm` | `VARCHAR(80)` | NO | - | Nama algoritma (`Multiple Linear Regression`) |
| `model_path` | `VARCHAR(255)` | NO | - | Path artefak (`model/model_kelompok.pkl`) |
| `dataset_checksum` | `VARCHAR(64)` | NO | - | SHA-256 file `dataset/data_mentah.csv` |
| `training_data_count` | `INT` | NO | - | Jumlah data latih (`487`) |
| `testing_data_count` | `INT` | NO | - | Jumlah data uji (`122`) |
| `feature_count` | `INT` | NO | - | Jumlah fitur input (`17`) |
| `r2_score` | `FLOAT` | NO | - | Skor R² testing (`0.659571`) |
| `mae` | `FLOAT` | NO | - | MAE testing dalam IDR (`19863289.83`) |
| `rmse` | `FLOAT` | NO | - | RMSE testing dalam IDR (`40643272.23`) |
| `metadata` | `JSON` | NO | - | Isi lengkap `model/model_metadata.json` |
| `is_active` | `TINYINT(1)` | NO | `INDEX` | Flag model aktif (`1` / `0`) |
| `trained_at` | `DATETIME` | NO | - | Timestamp pelatihan model (UTC) |
| `created_at` | `DATETIME` | NO | Default `NOW()` | Timestamp pendaftaran di database |

### 2.3 Tabel `prediction_histories`
Menyimpan riwayat seluruh prediksi tunggal (`POST /predict`) dan batch (`POST /predict/batch`) yang sukses dieksekusi dalam transaksi database.

| Kolom | Tipe Data | Null | Key / Index | Keterangan |
|---|---|---|---|---|
| `id` | `INT` | NO | PK, Auto Increment | ID internal riwayat |
| `prediction_code` | `VARCHAR(40)` | NO | `UNIQUE` | Kode unik prediksi (`PRD-...`) |
| `input_data` | `JSON` | NO | - | Payload input 17 fitur + `offered_price` |
| `predicted_price` | `DECIMAL(18,2)` | NO | - | Hasil estimasi model dalam IDR (`> 0`) |
| `offered_price` | `DECIMAL(18,2)` | YES | - | Harga penawaran opsional dari pengguna |
| `lower_bound` | `DECIMAL(18,2)` | YES | - | Batas bawah interval (`NULL` karena belum dikalibrasi) |
| `upper_bound` | `DECIMAL(18,2)` | YES | - | Batas atas interval (`NULL` karena belum dikalibrasi) |
| `price_difference` | `DECIMAL(18,2)` | YES | - | Selisih `offered_price - predicted_price` |
| `price_difference_percentage` | `DECIMAL(12,4)` | YES | - | Persentase selisih terhadap `predicted_price` |
| `market_comparison_status` | `VARCHAR(40)` | YES | - | Status perbandingan (`below_estimate`, `above_estimate`, `equal_estimate`) |
| `model_version_id` | `INT` | NO | `INDEX`, FK | Referensi ke `model_versions.id` |
| `result_metadata` | `JSON` | NO | - | Metadata hasil (peringatan, parameter model) |
| `created_at` | `DATETIME` | NO | `INDEX`, Default `NOW()` | Waktu transaksi prediksi (UTC) |

**Check Constraints:**
- `ck_history_price_positive`: `predicted_price > 0`
- `ck_history_offer_positive`: `offered_price IS NULL OR offered_price > 0`

---

## 3. Prosedur Migrasi & Impor Idempoten
1. **Bootstrap Schema:** `database/init.sql` membuat schema `autovalue_db` (`utf8mb4_unicode_ci`).
2. **Migrasi Skema:** `python -m alembic upgrade head` mengeksekusi revisi `0001`.
3. **Impor & Validasi Dataset:** `python -m scripts.import_dataset` memvalidasi:
   - Transformasi `clean_data(raw)` identik dengan `dataset/processed/data_bersih.csv`;
   - SHA-256 `dataset/data_mentah.csv` cocok dengan `dataset_checksum` pada `model/model_metadata.json`;
   - *Upsert* per 200 baris menggunakan `on_duplicate_key_update` berdasarkan `source_record_hash` dan pendaftaran aktif `model_versions` dalam satu transaksi atomik.
