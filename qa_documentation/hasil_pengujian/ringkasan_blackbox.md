# Ringkasan Hasil Pengujian Black-Box & Audit Dokumentasi — AutoValue

**Peran:** QA Black-Box Testing & Technical Documentation (Kelompok 1)  
**Waktu Eksekusi (UTC):** `2026-12-17T16:08:20.164261+00:00`  
**Hasil Keseluruhan:** **20/20 PASS (100.0%)**

## Checksum Artefak Sumber (Read-Only)

| File | SHA-256 |
|---|---|
| `model/model_kelompok.pkl` | `e527aa3503cf77731dca52df8c7c11a4539540776ed8650f1da474edee1eebc9` |
| `model/model_metadata.json` | `02dad00b7b7b2d49174d05e9fab30e235766bc2e9446bb1f5114b47eb1cb90b6` |
| `model/evaluation_metrics.json` | `c7ba62f204c42dabef0237ae56220833d1722a3fe77bc0c7af57d0d2ca10d85a` |
| `dataset/data_mentah.csv` | `06dda27f548d2f0d9816f033c89f465e1ba39f555e273d43b2444400eab08963` |
| `dataset/processed/data_bersih.csv` | `1a6bdd3bbb1b55a7065018ac70e1e425de70a733e4137208b3a59b8ffb9aa136` |

## Tabel Hasil Pengujian Black-Box

| ID | Kategori | Target | Input Ringkas | Hasil Aktual | Latensi (ms) | Status |
|---|---|---|---|---|---:|---|
| `BB-01` | Sistem | `GET /health` | Tanpa parameter | HTTP 200; healthy=True; components={'api': True, 'model': True, 'database': True} | 224.97 | **PASS** |
| `BB-02` | Frontend | `GET http://localhost:5173` | Akses root aplikasi SvelteKit | HTTP 200; html_bytes=1550 | 813.56 | **PASS** |
| `BB-03` | Sistem | `GET /metadata` | Tanpa parameter | HTTP 200; features=17; version=1.0.0-e527aa3503cf | 72.02 | **PASS** |
| `BB-04` | Sistem | `GET /docs & /openapi.json` | Inspeksi dokumentasi API interaktif | docs=200, openapi=200, total_paths=19 | 74.75 | **PASS** |
| `BB-05` | Konsistensi PKL | `POST /predict/batch` | 5 sampel uji dari model_metadata.json | HTTP 200; max_abs_diff=0.0000000000 IDR; all_history_saved=True | 93.34 | **PASS** |
| `BB-06` | Prediksi Demo | `POST /predict` | Input baru Toyota AVANZA G 1.3 2019, 45.000 km, offered=Rp165 jt | HTTP 200; prediksi=Rp209,199,536.05; offer_status=below_estimate; code=PRD-ca4cceed53db4cb0a65a01c7cc477313 | 17.73 | **PASS** |
| `BB-07` | Prediksi Demo | `POST /predict` | Input baru Toyota AVANZA G 1.3 2019, offered=Rp350 jt | HTTP 200; prediksi=Rp209,199,536.05; offer_status=above_estimate | 14.95 | **PASS** |
| `BB-08` | Validasi Negatif | `POST /predict` | brand='Ferrari' (di luar data training) | HTTP 422; code=UNSUPPORTED_CATEGORY; msg=Kategori belum dipelajari model. | 3.47 | **PASS** |
| `BB-09` | Validasi Negatif | `POST /predict` | brand='Toyota' + model='BR-V E 1.5' | HTTP 422; code=INVALID_BRAND_MODEL; msg=Kombinasi merek dan model tidak didukung training. | 3.76 | **PASS** |
| `BB-10` | Validasi Negatif | `POST /predict` | production_year=1800, mileage=-10 | HTTP 422; code=VALIDATION_ERROR; details=2 | 2.23 | **PASS** |
| `BB-11` | Validasi Negatif | `POST /predict` | Menambahkan field tak dikenal fuel_type='Bensin' | HTTP 422; code=VALIDATION_ERROR | 2.6 | **PASS** |
| `BB-12` | Boundary | `POST /predict` | production_year=2025, mileage=300000 (di luar rentang training) | HTTP 200; prediksi=Rp232,949,011.10; warnings_count=3 | 12.62 | **PASS** |
| `BB-13` | Benchmark | `POST /predict/benchmark` | Toyota AVANZA G 1.3 2019, limit=10, bins=10 | HTTP 200; count=9; median=Rp177,000,000; bins=10 | 47.25 | **PASS** |
| `BB-14` | Boundary | `POST /predict/benchmark` | Toyota tahun 1995 (tanpa listing historis ±2 thn) | HTTP 200; count=0; median=None; warnings=1 | 14.72 | **PASS** |
| `BB-15` | Fitur Inti | `POST /compare` | Bandingkan 2 kendaraan beserta offered_price | HTTP 200; cars=2; highest_idx=0 | 13.62 | **PASS** |
| `BB-16` | Fitur Inti | `POST /simulate` | 1 baseline + 2 skenario perubahan spesifikasi | HTTP 200; baseline=Rp92,493,519.69; scenarios=2 | 17.68 | **PASS** |
| `BB-17` | Eksplorasi Data | `GET /cars, /cars/{id}, /cars/999999` | Filter brand=Toyota + detail + ID tidak ada | list=200 (total=171); detail=200; missing=404 | 24.05 | **PASS** |
| `BB-18` | Analitik Pasar | `GET /analytics/*` | summary, distributions, relationships | codes=(200,200,200); total_cars=609 | 65.24 | **PASS** |
| `BB-19` | Persistensi DB | `GET /predictions/history & /{id}` | Verifikasi snapshot PRD-ca4cceed53db4cb0a65a01c7cc477313 tersimpan di MySQL | list=200 (total=42); detail=200; code_match=True | 42.38 | **PASS** |
| `BB-20` | Model & Boundary | `GET /dataset*, /model*, & POST /predict/batch (51 item)` | 5 endpoint metadata/evaluasi + batch 51 item melebihi batas 50 | GETs=(200,200,200,200,200); dict_rows=20; batch_51=422 | 20.99 | **PASS** |

## Konsistensi Prediksi `.pkl` vs Notebook (5 Sampel Uji)

| Sampel | Prediksi Notebook (IDR) | Prediksi API `.pkl` (IDR) | Selisih Absolut (IDR) | History Tersimpan |
|---|---:|---:|---:|---|
| Daihatsu AYLA R 1.2 (2017) | 92,493,519.69 | 92,493,519.69 | 0.0000000000 | True |
| Daihatsu AYLA R DLX 1.2 (2019) | 105,657,678.40 | 105,657,678.40 | 0.0000000000 | True |
| Honda BRIO RS 1.2 (2020) | 180,675,730.80 | 180,675,730.80 | 0.0000000000 | True |
| Mitsubishi XPANDER ULTIMATE 1.5 (2018) | 206,487,254.52 | 206,487,254.52 | 0.0000000000 | True |
| Toyota RUSH S TRD SPORTIVO 1.5 (2018) | 220,178,861.14 | 220,178,861.14 | 0.0000000000 | True |
