# Panduan Kontrak API & Integrasi Frontend AutoValue

**Disusun oleh:** QA Black-Box Testing & Technical Documentation (Kelompok 1)  
**Sumber Verifikasi:** `app/main.py`, `app/routers/*.py`, `app/schemas/*.py`, `app/utils/response.py`, dan `app/frontend/src/`  
**Base URL Lokal:** Backend `http://127.0.0.1:5001` | Frontend `http://localhost:5173`

---

## 1. Standar Envelope Respons & Error Handling

### 1.1 Envelope Sukses
Seluruh endpoint mengembalikan format seragam:
```json
{
  "status": "sukses",
  "message": "Data berhasil diperoleh",
  "data": {}
}
```
- **Khusus `POST /predict`:** Field root `"prediksi": <float>` tetap disertakan bersama `"data"` untuk menjaga kompatibilitas kontrak modul.
- **Endpoint Paginasi (`/cars`, `/predictions/history`):** Menambahkan objek `"pagination": {"page": 1, "limit": 20, "total": 609, "total_pages": 31}`.

### 1.2 Envelope Error & Kode HTTP
```json
{
  "status": "error",
  "message": "Penjelasan singkat error",
  "error": {
    "code": "ERROR_CODE",
    "details": []
  }
}
```
| HTTP | `error.code` | Kondisi Pemicu |
|---:|---|---|
| `400` | `UNUSABLE_ESTIMATE` | Hasil prediksi tidak hingga, `<= 0`, atau `> 1e15` |
| `404` | `NOT_FOUND` | ID listing mobil atau riwayat prediksi tidak ditemukan |
| `422` | `VALIDATION_ERROR` | Tipe/batas skema Pydantic gagal, field ekstra (`extra='forbid'`), atau batch `> 50` |
| `422` | `UNSUPPORTED_CATEGORY` | Nilai kategori (`brand`, `model`, `transmission`, `location`) di luar data latih |
| `422` | `INVALID_BRAND_MODEL` | Pasangan `brand` dan `model` tidak dikenal pada data latih |
| `500` | `INTERNAL_ERROR` | Kesalahan tak terduga pada server |
| `503` | `MODEL_UNAVAILABLE` / `DATABASE_UNAVAILABLE` / `SERVICE_DEGRADED` | Artefak model belum siap atau koneksi MySQL gagal |

---

## 2. Pemetaan 19 Endpoint API terhadap 10 Fitur & 7 Menu Frontend

| Kelompok Fitur | Method & Endpoint | Parameter / Body Utama | Halaman Frontend |
|---|---|---|---|
| **1. Prediksi Harga** | `POST /predict` | `CarInput` (17 fitur wajib + `offered_price` opsional) | `/prediction` |
| **1. Prediksi Harga** | `POST /predict/batch` | `{"cars": [CarInput, ...]}` (`1..50` item) | `/prediction` (tab Batch) |
| **2. Benchmark Historis** | `POST /predict/benchmark` | `{"car": CarInput, "limit": 1..20, "bins": 2..50}` | `/prediction` (panel Benchmark) |
| **3. Perbandingan Mobil** | `POST /compare` | `{"cars": [CarInput, ...]}` (`2..5` mobil atau `1` mobil dengan `offered_price`) | `/comparison` |
| **4. Simulasi Harga** | `POST /simulate` | `{"baseline": CarInput, "changes" / "scenarios"}` (maks. `10` skenario) | `/simulation` |
| **5. Eksplorasi Data Mobil** | `GET /cars` | `q`, `brand`, `model`, `transmission`, `location`, rentang tahun/km/harga, `sort_by`, `sort_order`, `page`, `limit` (`1..100`) | `/cars` |
| **5. Eksplorasi Data Mobil** | `GET /cars/{id}` | `id >= 1` | `/cars/[id]` |
| **6. Analisis Harga Pasar** | `GET /analytics/summary` | `CarFilters` opsional | `/` (Dashboard) |
| **6. Analisis Harga Pasar** | `GET /analytics/distributions` | `CarFilters`, `group_by`, `bins` (`2..50`), `page`, `limit` | `/` (Dashboard) |
| **6. Analisis Harga Pasar** | `GET /analytics/relationships` | `CarFilters`, `x` (`mileage` / `production_year`), `limit` (`1..500`) | `/` (Dashboard) |
| **7. Riwayat Prediksi** | `GET /predictions/history` | `q`, `brand`, `model`, `model_version`, `created_from/to`, `price_min/max`, `page`, `limit` | `/history` |
| **7. Riwayat Prediksi** | `GET /predictions/history/{id}` | `id >= 1` | `/history/[id]` |
| **8. Informasi Dataset** | `GET /dataset` | Tanpa parameter | `/model` |
| **8. Informasi Dataset** | `GET /dataset/dictionary` | Tanpa parameter (mengembalikan 20 atribut sumber) | `/model` |
| **9. Evaluasi Model** | `GET /model` | `include_versions` (`bool`, default `false`) | `/model` |
| **9. Evaluasi Model** | `GET /model/evaluation` | Tanpa parameter (metrik train/test/baseline/CV/visualisasi) | `/model` |
| **9. Evaluasi Model** | `GET /model/coefficients` | Tanpa parameter (intercept, 125 koefisien, skala scaler) | `/model` |
| **10. Integrasi & Sistem** | `GET /metadata` | Kontrak form 17 fitur, `brand_models`, `groups`, `limits`, `examples` | Global shell & form |
| **10. Integrasi & Sistem** | `GET /health` | Status komponen `api`, `model`, `database` | Global shell (tiap 60 dtk) |

---

## 3. Aturan Integrasi & Perilaku Frontend
1. **CORS Backend:** Diatur di `.env` (`CORS_ORIGINS=http://localhost:3000,http://localhost:5173`) untuk metode `GET` dan `POST` dengan header `Content-Type`.
2. **Sinkronisasi Metadata:** Frontend memuat `GET /metadata` satu kali saat inisialisasi `AppShell`, merender input dinamis, memfilter dropdown `model` berdasarkan `brand`, dan mengosongkan `model` setiap kali `brand` diganti.
3. **Kejujuran Transaksi:** Hanya `POST /predict` dan `POST /predict/batch` yang menyimpan riwayat ke MySQL; `benchmark`, `compare`, dan `simulate` tidak menulis ke tabel `prediction_histories`.
4. **Konfigurasi Lingkungan Frontend:** Menggunakan `app/frontend/.env` (`PUBLIC_API_BASE_URL=http://localhost:5001`), dibaca melalui `$app/env/public` pada `src/env.ts`.
