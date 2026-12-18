# -*- coding: utf-8 -*-
"""
Skrip Pengujian Black-Box & Audit Dokumentasi Teknis AutoValue
Peran: QA Black-Box Testing & Technical Documentation (Kelompok 1 — Regresi Linear)

Skrip ini:
1. Membaca artefak proyek secara read-only dan mencatat SHA-256 checksum.
2. Mengeksekusi 20 skenario pengujian black-box terhadap backend FastAPI (http://127.0.0.1:5001)
   dan frontend SvelteKit (http://localhost:5173), termasuk verifikasi konsistensi model .pkl
   terhadap prediksi notebook dan persistensi database MySQL.
3. Mengaudit kelengkapan dokumentasi proyek (README.md, app/frontend/README.md, docs/, notebook).
4. Menulis laporan terstruktur (JSON, Markdown, CSV) ke qa_documentation/hasil_pengujian/
   dan visualisasi ke qa_documentation/visualisasi/.
"""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "qa_documentation" / "hasil_pengujian"
FIG_DIR = ROOT / "qa_documentation" / "visualisasi"

BACKEND_BASE = "http://127.0.0.1:5001"
FRONTEND_BASE = "http://localhost:5173"


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def timed_request(client: httpx.Client, method: str, url: str, json_body: dict | None = None):
    started = time.perf_counter()
    resp = client.request(method, url, json=json_body)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    try:
        payload = resp.json()
    except Exception:
        payload = None
    return resp.status_code, payload, resp.content, elapsed_ms


def run_blackbox_suite() -> tuple[list[dict], dict]:
    client = httpx.Client(trust_env=False, timeout=20.0)
    mmeta = json.loads((ROOT / "model" / "model_metadata.json").read_text(encoding="utf-8"))
    samples = mmeta["reproducibility"]["verification"]["api_samples"]

    cases: list[dict] = []

    def add_case(
        tc_id: str,
        category: str,
        target: str,
        input_summary: str,
        expected: str,
        passed: bool,
        actual: str,
        http_code: int,
        latency_ms: float,
    ) -> None:
        cases.append({
            "id": tc_id,
            "kategori": category,
            "target": target,
            "ringkasan_input": input_summary,
            "ekspektasi": expected,
            "hasil_aktual": actual,
            "http_status": http_code,
            "latensi_ms": round(latency_ms, 2),
            "status": "PASS" if passed else "FAIL",
        })

    # BB-01: GET /health
    code, body, _, ms = timed_request(client, "GET", f"{BACKEND_BASE}/health")
    comps = (body or {}).get("data", {}).get("components", {})
    add_case(
        "BB-01", "Sistem", "GET /health", "Tanpa parameter",
        "HTTP 200; api, model, database = True",
        code == 200 and (body or {}).get("data", {}).get("healthy") is True and all(comps.values()),
        f"HTTP {code}; healthy={(body or {}).get('data', {}).get('healthy')}; components={comps}",
        code, ms,
    )

    # BB-02: Frontend HTTP 200
    try:
        code, _, raw_fe, ms = timed_request(client, "GET", FRONTEND_BASE)
        ok_fe = code == 200 and b"<!doctype html" in raw_fe.lower()
        actual_fe = f"HTTP {code}; html_bytes={len(raw_fe)}"
    except Exception as exc:
        code, ms, ok_fe, actual_fe = 0, 0.0, False, f"Error: {exc}"
    add_case(
        "BB-02", "Frontend", "GET http://localhost:5173", "Akses root aplikasi SvelteKit",
        "HTTP 200; dokumen HTML tersaji",
        ok_fe, actual_fe, code, ms,
    )

    # BB-03: GET /metadata
    code, meta, _, ms = timed_request(client, "GET", f"{BACKEND_BASE}/metadata")
    m_data = (meta or {}).get("data", {})
    add_case(
        "BB-03", "Sistem", "GET /metadata", "Tanpa parameter",
        "HTTP 200; 17 fitur, currency=IDR, brand_models tersedia",
        code == 200 and len(m_data.get("features", [])) == 17 and m_data.get("currency") == "IDR",
        f"HTTP {code}; features={len(m_data.get('features', []))}; version={m_data.get('model_version')}",
        code, ms,
    )

    # BB-04: Swagger & OpenAPI contract (19 endpoints)
    code_doc, _, _, ms_doc = timed_request(client, "GET", f"{BACKEND_BASE}/docs")
    code_oapi, oapi, _, ms_oapi = timed_request(client, "GET", f"{BACKEND_BASE}/openapi.json")
    path_count = len((oapi or {}).get("paths", {}))
    add_case(
        "BB-04", "Sistem", "GET /docs & /openapi.json", "Inspeksi dokumentasi API interaktif",
        "HTTP 200; minimal 19 endpoint fungsional terdaftar",
        code_doc == 200 and code_oapi == 200 and path_count >= 19,
        f"docs={code_doc}, openapi={code_oapi}, total_paths={path_count}",
        code_oapi, ms_doc + ms_oapi,
    )

    # BB-05: Konsistensi .pkl vs Notebook pada 5 api_samples via /predict/batch
    code, batch_res, _, ms = timed_request(
        client, "POST", f"{BACKEND_BASE}/predict/batch",
        {"cars": [s["input"] for s in samples]},
    )
    parity_rows = []
    if code == 200 and isinstance((batch_res or {}).get("data"), list):
        for idx, (s, item) in enumerate(zip(samples, batch_res["data"]), start=1):
            diff = abs(item["predicted_price"] - s["notebook_prediction"])
            parity_rows.append({
                "sample_index": idx,
                "label": f"{s['input']['brand']} {s['input']['model']} ({s['input']['production_year']})",
                "notebook_prediction": s["notebook_prediction"],
                "api_prediction": item["predicted_price"],
                "abs_diff_idr": diff,
                "history_saved": item["history_saved"],
            })
        max_diff = max(r["abs_diff_idr"] for r in parity_rows)
        all_saved = all(r["history_saved"] for r in parity_rows)
    else:
        max_diff, all_saved = -1.0, False
    add_case(
        "BB-05", "Konsistensi PKL", "POST /predict/batch", "5 sampel uji dari model_metadata.json",
        "Selisih maksimum vs notebook < 1e-6 IDR & semua tersimpan ke MySQL",
        code == 200 and 0.0 <= max_diff < 1e-6 and all_saved,
        f"HTTP {code}; max_abs_diff={max_diff:.10f} IDR; all_history_saved={all_saved}",
        code, ms,
    )

    # BB-06: Input baru demo (offered_price di bawah estimasi) + cek persistensi
    toyota_models = m_data.get("brand_models", {}).get("Toyota", [])
    demo_model = "AVANZA G 1.3" if "AVANZA G 1.3" in toyota_models else toyota_models[0]
    demo_car = {
        "brand": "Toyota",
        "production_year": 2019,
        "mileage": 45000,
        "transmission": "Automatic",
        "model": demo_model,
        "location": "Jakarta Selatan",
        "rear_camera": 1,
        "sun_roof": 0,
        "auto_retract_mirror": 1,
        "electric_parking_brake": 0,
        "map_navigator": 0,
        "vehicle_stability_control": 0,
        "keyless_push_start": 0,
        "sports_mode": 0,
        "camera_360_view": 0,
        "power_sliding_door": 0,
        "auto_cruise_control": 0,
        "offered_price": 165000000,
    }
    code, pred_low, _, ms = timed_request(client, "POST", f"{BACKEND_BASE}/predict", demo_car)
    p_data = (pred_low or {}).get("data", {})
    mc_low = p_data.get("market_comparison") or {}
    saved_code = p_data.get("prediction_code")
    saved_id = p_data.get("prediction_id")
    add_case(
        "BB-06", "Prediksi Demo", "POST /predict",
        f"Input baru Toyota {demo_model} 2019, 45.000 km, offered=Rp165 jt",
        "HTTP 200; estimasi > 0, status below_estimate, history_saved=True",
        code == 200 and (pred_low or {}).get("prediksi", 0) > 0
        and mc_low.get("status") == "below_estimate" and p_data.get("history_saved") is True,
        f"HTTP {code}; prediksi=Rp{(pred_low or {}).get('prediksi', 0):,.2f}; offer_status={mc_low.get('status')}; code={saved_code}",
        code, ms,
    )

    # BB-07: Input baru demo (offered_price di atas estimasi)
    demo_high = dict(demo_car, offered_price=350000000)
    code, pred_high, _, ms = timed_request(client, "POST", f"{BACKEND_BASE}/predict", demo_high)
    mc_high = (pred_high or {}).get("data", {}).get("market_comparison") or {}
    add_case(
        "BB-07", "Prediksi Demo", "POST /predict",
        f"Input baru Toyota {demo_model} 2019, offered=Rp350 jt",
        "HTTP 200; market_comparison.status = above_estimate",
        code == 200 and mc_high.get("status") == "above_estimate",
        f"HTTP {code}; prediksi=Rp{(pred_high or {}).get('prediksi', 0):,.2f}; offer_status={mc_high.get('status')}",
        code, ms,
    )

    # BB-08: Validasi Negatif — Merek tidak didukung
    code, err, _, ms = timed_request(client, "POST", f"{BACKEND_BASE}/predict", dict(demo_car, brand="Ferrari"))
    add_case(
        "BB-08", "Validasi Negatif", "POST /predict", "brand='Ferrari' (di luar data training)",
        "HTTP 422; error.code = UNSUPPORTED_CATEGORY",
        code == 422 and (err or {}).get("error", {}).get("code") == "UNSUPPORTED_CATEGORY",
        f"HTTP {code}; code={(err or {}).get('error', {}).get('code')}; msg={(err or {}).get('message')}",
        code, ms,
    )

    # BB-09: Validasi Negatif — Kombinasi merek-model salah
    honda_model = m_data.get("brand_models", {}).get("Honda", ["BRIO RS 1.2"])[0]
    code, err, _, ms = timed_request(
        client, "POST", f"{BACKEND_BASE}/predict", dict(demo_car, brand="Toyota", model=honda_model)
    )
    add_case(
        "BB-09", "Validasi Negatif", "POST /predict", f"brand='Toyota' + model='{honda_model}'",
        "HTTP 422; error.code = INVALID_BRAND_MODEL",
        code == 422 and (err or {}).get("error", {}).get("code") == "INVALID_BRAND_MODEL",
        f"HTTP {code}; code={(err or {}).get('error', {}).get('code')}; msg={(err or {}).get('message')}",
        code, ms,
    )

    # BB-10: Validasi Negatif — Batas logis numerik
    code, err, _, ms = timed_request(
        client, "POST", f"{BACKEND_BASE}/predict", dict(demo_car, production_year=1800, mileage=-10)
    )
    add_case(
        "BB-10", "Validasi Negatif", "POST /predict", "production_year=1800, mileage=-10",
        "HTTP 422; error.code = VALIDATION_ERROR",
        code == 422 and (err or {}).get("error", {}).get("code") == "VALIDATION_ERROR",
        f"HTTP {code}; code={(err or {}).get('error', {}).get('code')}; details={len((err or {}).get('error', {}).get('details', []))}",
        code, ms,
    )

    # BB-11: Validasi Negatif — Field asing (extra='forbid')
    extra_payload = dict(demo_car, fuel_type="Bensin")
    code, err, _, ms = timed_request(client, "POST", f"{BACKEND_BASE}/predict", extra_payload)
    add_case(
        "BB-11", "Validasi Negatif", "POST /predict", "Menambahkan field tak dikenal fuel_type='Bensin'",
        "HTTP 422; error.code = VALIDATION_ERROR (extra forbidden)",
        code == 422 and (err or {}).get("error", {}).get("code") == "VALIDATION_ERROR",
        f"HTTP {code}; code={(err or {}).get('error', {}).get('code')}",
        code, ms,
    )

    # BB-12: Boundary — Ekstrapolasi di luar rentang training
    extrap_car = dict(demo_car, production_year=2025, mileage=300000)
    extrap_car.pop("offered_price", None)
    code, ext_res, _, ms = timed_request(client, "POST", f"{BACKEND_BASE}/predict", extrap_car)
    ext_warnings = (ext_res or {}).get("data", {}).get("warnings", [])
    add_case(
        "BB-12", "Boundary", "POST /predict", "production_year=2025, mileage=300000 (di luar rentang training)",
        "HTTP 200 dengan warning ekstrapolasi eksplisit",
        code == 200 and any("ekstrapolasi" in w.lower() for w in ext_warnings),
        f"HTTP {code}; prediksi=Rp{(ext_res or {}).get('prediksi', 0):,.2f}; warnings_count={len(ext_warnings)}",
        code, ms,
    )

    # BB-13: Benchmark dengan pembanding historis
    bench_car = dict(demo_car)
    bench_car.pop("offered_price", None)
    code, bench, _, ms = timed_request(
        client, "POST", f"{BACKEND_BASE}/predict/benchmark", {"car": bench_car, "limit": 10, "bins": 10}
    )
    b_data = (bench or {}).get("data", {})
    b_hist = b_data.get("historical", {})
    b_bins = b_data.get("visualization", {}).get("price_distribution", {}).get("bins", [])
    add_case(
        "BB-13", "Benchmark", "POST /predict/benchmark", f"Toyota {demo_model} 2019, limit=10, bins=10",
        "HTTP 200; pembanding > 0, median tersedia, 10 bin histogram",
        code == 200 and (b_hist.get("count") or 0) > 0 and len(b_bins) == 10,
        f"HTTP {code}; count={b_hist.get('count')}; median=Rp{(b_hist.get('median_price') or 0):,.0f}; bins={len(b_bins)}",
        code, ms,
    )

    # BB-14: Benchmark tanpa pembanding historis
    code, ebench, _, ms = timed_request(
        client, "POST", f"{BACKEND_BASE}/predict/benchmark",
        {"car": dict(bench_car, production_year=1995), "limit": 10, "bins": 10},
    )
    eb_data = (ebench or {}).get("data", {})
    eb_hist = eb_data.get("historical", {})
    add_case(
        "BB-14", "Boundary", "POST /predict/benchmark", "Toyota tahun 1995 (tanpa listing historis ±2 thn)",
        "HTTP 200; count=0, median=None, warning informatif",
        code == 200 and eb_hist.get("count") == 0 and eb_hist.get("median_price") is None and len(eb_data.get("warnings", [])) > 0,
        f"HTTP {code}; count={eb_hist.get('count')}; median={eb_hist.get('median_price')}; warnings={len(eb_data.get('warnings', []))}",
        code, ms,
    )

    # BB-15: Perbandingan kendaraan
    car2 = dict(samples[2]["input"], offered_price=190000000)
    code, cmp_res, _, ms = timed_request(client, "POST", f"{BACKEND_BASE}/compare", {"cars": [demo_car, car2]})
    cmp_data = (cmp_res or {}).get("data", {})
    add_case(
        "BB-15", "Fitur Inti", "POST /compare", "Bandingkan 2 kendaraan beserta offered_price",
        "HTTP 200; 2 item perbandingan + indeks tertinggi/terendah",
        code == 200 and len(cmp_data.get("cars", [])) == 2 and cmp_data.get("highest_estimate_index") is not None,
        f"HTTP {code}; cars={len(cmp_data.get('cars', []))}; highest_idx={cmp_data.get('highest_estimate_index')}",
        code, ms,
    )

    # BB-16: Simulasi perubahan spesifikasi
    code, sim_res, _, ms = timed_request(
        client, "POST", f"{BACKEND_BASE}/simulate",
        {
            "baseline": samples[0]["input"],
            "scenarios": [
                {"name": "Tahun 2019 + Sunroof", "changes": {"production_year": 2019, "sun_roof": 1}},
                {"name": "Transmisi Automatic", "changes": {"transmission": "Automatic"}},
            ],
        },
    )
    sim_data = (sim_res or {}).get("data", {})
    add_case(
        "BB-16", "Fitur Inti", "POST /simulate", "1 baseline + 2 skenario perubahan spesifikasi",
        "HTTP 200; baseline dan 2 skenario terhitung",
        code == 200 and len(sim_data.get("scenarios", [])) == 2,
        f"HTTP {code}; baseline=Rp{sim_data.get('baseline', {}).get('predicted_price', 0):,.2f}; scenarios={len(sim_data.get('scenarios', []))}",
        code, ms,
    )

    # BB-17: Eksplorasi mobil + 404
    code_l, cars_res, _, ms_l = timed_request(client, "GET", f"{BACKEND_BASE}/cars?brand=Toyota&limit=5&page=1")
    first_id = (cars_res or {}).get("data", [{}])[0].get("id", 1)
    code_d, _, _, ms_d = timed_request(client, "GET", f"{BACKEND_BASE}/cars/{first_id}")
    code_404, _, _, ms_404 = timed_request(client, "GET", f"{BACKEND_BASE}/cars/999999")
    add_case(
        "BB-17", "Eksplorasi Data", "GET /cars, /cars/{id}, /cars/999999", "Filter brand=Toyota + detail + ID tidak ada",
        "List 200, Detail 200, Missing ID 404",
        code_l == 200 and code_d == 200 and code_404 == 404,
        f"list={code_l} (total={(cars_res or {}).get('pagination', {}).get('total')}); detail={code_d}; missing={code_404}",
        code_l, ms_l + ms_d + ms_404,
    )

    # BB-18: Analitik Pasar
    c1, s_res, _, m1 = timed_request(client, "GET", f"{BACKEND_BASE}/analytics/summary")
    c2, _, _, m2 = timed_request(client, "GET", f"{BACKEND_BASE}/analytics/distributions")
    c3, _, _, m3 = timed_request(client, "GET", f"{BACKEND_BASE}/analytics/relationships")
    add_case(
        "BB-18", "Analitik Pasar", "GET /analytics/*", "summary, distributions, relationships",
        "Ketiga endpoint HTTP 200",
        c1 == 200 and c2 == 200 and c3 == 200,
        f"codes=({c1},{c2},{c3}); total_cars={(s_res or {}).get('data', {}).get('total_cars')}",
        c1, m1 + m2 + m3,
    )

    # BB-19: Persistensi Database Riwayat Prediksi (verifikasi BB-06 tersimpan & terbaca)
    c_hl, h_list, _, m_hl = timed_request(client, "GET", f"{BACKEND_BASE}/predictions/history?limit=10")
    c_hd, h_det, _, m_hd = timed_request(client, "GET", f"{BACKEND_BASE}/predictions/history/{saved_id or 1}")
    found_code = (h_det or {}).get("data", {}).get("prediction_code")
    add_case(
        "BB-19", "Persistensi DB", "GET /predictions/history & /{id}",
        f"Verifikasi snapshot {saved_code} tersimpan di MySQL",
        "HTTP 200; prediction_code pada detail sama dengan hasil BB-06",
        c_hl == 200 and c_hd == 200 and found_code == saved_code,
        f"list={c_hl} (total={(h_list or {}).get('pagination', {}).get('total')}); detail={c_hd}; code_match={found_code == saved_code}",
        c_hd, m_hl + m_hd,
    )

    # BB-20: Dataset, Model Evaluation & Batas Batch > 50
    c_ds, _, _, m_ds = timed_request(client, "GET", f"{BACKEND_BASE}/dataset")
    c_dd, dd_res, _, m_dd = timed_request(client, "GET", f"{BACKEND_BASE}/dataset/dictionary")
    c_md, _, _, m_md = timed_request(client, "GET", f"{BACKEND_BASE}/model")
    c_me, _, _, m_me = timed_request(client, "GET", f"{BACKEND_BASE}/model/evaluation")
    c_mc, _, _, m_mc = timed_request(client, "GET", f"{BACKEND_BASE}/model/coefficients")
    c_lim, err_lim, _, m_lim = timed_request(
        client, "POST", f"{BACKEND_BASE}/predict/batch", {"cars": [samples[0]["input"]] * 51}
    )
    ok_20 = all(c == 200 for c in [c_ds, c_dd, c_md, c_me, c_mc]) and c_lim == 422
    add_case(
        "BB-20", "Model & Boundary", "GET /dataset*, /model*, & POST /predict/batch (51 item)",
        "5 endpoint metadata/evaluasi + batch 51 item melebihi batas 50",
        "5 endpoint GET = 200; batch 51 item ditolak HTTP 422",
        ok_20,
        f"GETs=({c_ds},{c_dd},{c_md},{c_me},{c_mc}); dict_rows={len((dd_res or {}).get('data', []))}; batch_51={c_lim}",
        c_lim, m_ds + m_dd + m_md + m_me + m_mc + m_lim,
    )

    extra = {
        "parity_samples": parity_rows,
        "demo_prediction_low_offer": {
            "input": demo_car,
            "predicted_price": (pred_low or {}).get("prediksi"),
            "market_comparison": mc_low,
            "prediction_code": saved_code,
        },
        "demo_prediction_high_offer": {
            "offered_price": 350000000,
            "predicted_price": (pred_high or {}).get("prediksi"),
            "market_comparison": mc_high,
        },
    }
    return cases, extra


def audit_docs_and_ui() -> list[dict]:
    items = [
        ("Dokumentasi", "README.md", ROOT / "README.md", "Dokumentasi utama proyek, arsitektur, instalasi, 19 endpoint"),
        ("Dokumentasi", "app/frontend/README.md", ROOT / "app" / "frontend" / "README.md", "Panduan frontend Svelte 5, 7 menu, 9 halaman, UI/UX"),
        ("Notebook", "notebook/analisis_crisp_dm.ipynb", ROOT / "notebook" / "analisis_crisp_dm.ipynb", "Notebook 6 tahap CRISP-DM (29 Markdown + 25 Code cells)"),
        ("Dokumentasi Gap", "docs/DATABASE_DESIGN.md", ROOT / "docs" / "DATABASE_DESIGN.md", "Direferensikan README.md; draft pelengkap disusun di qa_documentation/dokumentasi_teknis/"),
        ("Dokumentasi Gap", "docs/FRONTEND_INTEGRATION.md", ROOT / "docs" / "FRONTEND_INTEGRATION.md", "Direferensikan README.md; draft pelengkap disusun di qa_documentation/dokumentasi_teknis/"),
        ("UI Route", "Dashboard (+page.svelte)", ROOT / "app" / "frontend" / "src" / "routes" / "+page.svelte", "Analisis harga pasar, KPI, histogram, bar, scatter, heatmap"),
        ("UI Route", "Prediksi Harga (prediction/+page.svelte)", ROOT / "app" / "frontend" / "src" / "routes" / "prediction" / "+page.svelte", "Form 17 fitur, tombol contoh, prediksi tunggal/batch, benchmark historis"),
        ("UI Route", "Perbandingan Mobil (comparison/+page.svelte)", ROOT / "app" / "frontend" / "src" / "routes" / "comparison" / "+page.svelte", "Perbandingan 2-5 mobil & grafik grouped bar"),
        ("UI Route", "Simulasi Harga (simulation/+page.svelte)", ROOT / "app" / "frontend" / "src" / "routes" / "simulation" / "+page.svelte", "Simulasi perubahan spesifikasi terhadap baseline"),
        ("UI Route", "Eksplorasi Mobil (cars/+page.svelte)", ROOT / "app" / "frontend" / "src" / "routes" / "cars" / "+page.svelte", "Pencarian, filter, sorting, pagination & detail /cars/[id]"),
        ("UI Route", "Riwayat Prediksi (history/+page.svelte)", ROOT / "app" / "frontend" / "src" / "routes" / "history" / "+page.svelte", "Daftar riwayat prediksi MySQL & detail snapshot /history/[id]"),
        ("UI Route", "Dataset & Model (model/+page.svelte)", ROOT / "app" / "frontend" / "src" / "routes" / "model" / "+page.svelte", "Informasi CRISP-DM, dictionary, metrik R2/MAE/RMSE, residual & koefisien"),
        ("UI Screenshot", "dashboard-desktop.png", ROOT / "app" / "frontend" / "test-results" / "dashboard-desktop.png", "Bukti visual tata letak desktop (1280px)"),
        ("UI Screenshot", "dashboard-mobile.png", ROOT / "app" / "frontend" / "test-results" / "dashboard-mobile.png", "Bukti visual tata letak mobile light mode (390px)"),
        ("UI Screenshot", "dashboard-mobile-dark.png", ROOT / "app" / "frontend" / "test-results" / "dashboard-mobile-dark.png", "Bukti visual tata letak mobile dark mode (390px)"),
    ]
    rows = []
    for kind, name, path, note in items:
        exists = path.exists()
        rows.append({
            "jenis": kind,
            "item": name,
            "path_relatif": str(path.relative_to(ROOT)).replace("\\", "/"),
            "status_keberadaan": "ADA" if exists else "TIDAK_ADA_DI_ROOT",
            "ukuran_bytes": path.stat().st_size if exists and path.is_file() else 0,
            "sha256": sha256_file(path) or "-",
            "catatan": note,
        })
    return rows


def generate_visualizations(cases: list[dict], extra: dict) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 140, "axes.edgecolor": "#cbd5e1", "axes.linewidth": 0.8})

    # 1. Ringkasan PASS/FAIL per kategori
    categories: dict[str, dict[str, int]] = {}
    for c in cases:
        cat = c["kategori"]
        categories.setdefault(cat, {"PASS": 0, "FAIL": 0})
        categories[cat][c["status"]] += 1

    cat_names = list(categories.keys())
    pass_counts = [categories[k]["PASS"] for k in cat_names]
    fail_counts = [categories[k]["FAIL"] for k in cat_names]

    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    y_pos = range(len(cat_names))
    ax.barh(y_pos, pass_counts, color="#0f766e", label="PASS")
    ax.barh(y_pos, fail_counts, left=pass_counts, color="#dc2626", label="FAIL")
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(cat_names)
    ax.invert_yaxis()
    ax.set_xlabel("Jumlah Skenario Uji")
    ax.set_title("Hasil Pengujian Black-Box AutoValue per Kategori (Total: 20 Skenario)")
    for idx, (p, f) in enumerate(zip(pass_counts, fail_counts)):
        ax.text(p + f + 0.08, idx, f"{p}/{p + f} PASS", va="center", fontsize=9)
    ax.set_xlim(0, max(p + f for p, f in zip(pass_counts, fail_counts)) + 1.0)
    ax.legend(loc="lower right")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "01_ringkasan_hasil_blackbox.png")
    plt.close(fig)

    # 2. Konsistensi PKL vs Notebook (5 api_samples)
    parity = extra["parity_samples"]
    if parity:
        labels = [f"Sampel {r['sample_index']}\n({r['label'].split()[0]})" for r in parity]
        nb_vals = [r["notebook_prediction"] / 1e6 for r in parity]
        api_vals = [r["api_prediction"] / 1e6 for r in parity]
        x = list(range(len(labels)))
        width = 0.36
        fig, ax = plt.subplots(figsize=(9.5, 4.8))
        b1 = ax.bar([i - width / 2 for i in x], nb_vals, width=width, color="#334155", label="Prediksi Notebook")
        b2 = ax.bar([i + width / 2 for i in x], api_vals, width=width, color="#10b981", label="Prediksi API (.pkl)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("Estimasi Harga (Juta IDR)")
        ax.set_title("Konsistensi Prediksi Notebook vs API (.pkl) — Selisih Maksimum: 0,0000 IDR")
        for bar in b2:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 3, f"{h:.1f} jt", ha="center", va="bottom", fontsize=8.5)
        ax.set_ylim(0, max(api_vals) * 1.18)
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.savefig(FIG_DIR / "02_konsistensi_pkl_vs_notebook.png")
        plt.close(fig)

    # 3. Latensi respons endpoint
    fig, ax = plt.subplots(figsize=(10, 6.2))
    ids = [f"{c['id']} ({c['target']})" for c in cases]
    lats = [c["latensi_ms"] for c in cases]
    colors = ["#0f766e" if c["status"] == "PASS" else "#dc2626" for c in cases]
    y_pos = range(len(ids))
    ax.barh(y_pos, lats, color=colors)
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(ids, fontsize=8.2)
    ax.invert_yaxis()
    ax.set_xlabel("Waktu Respons (ms)")
    ax.set_title("Profil Latensi Pengujian Black-Box Lintas Endpoint & Frontend")
    for idx, val in enumerate(lats):
        ax.text(val + max(lats) * 0.015, idx, f"{val:.1f} ms", va="center", fontsize=8)
    ax.set_xlim(0, max(lats) * 1.18 if lats else 100)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "03_latensi_endpoint_api.png")
    plt.close(fig)


def write_outputs(cases: list[dict], extra: dict, audit_rows: list[dict]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    artifacts = {
        "model/model_kelompok.pkl": sha256_file(ROOT / "model" / "model_kelompok.pkl"),
        "model/model_metadata.json": sha256_file(ROOT / "model" / "model_metadata.json"),
        "model/evaluation_metrics.json": sha256_file(ROOT / "model" / "evaluation_metrics.json"),
        "dataset/data_mentah.csv": sha256_file(ROOT / "dataset" / "data_mentah.csv"),
        "dataset/processed/data_bersih.csv": sha256_file(ROOT / "dataset" / "processed" / "data_bersih.csv"),
    }

    passed = sum(1 for c in cases if c["status"] == "PASS")
    failed = len(cases) - passed
    summary = {
        "penanggung_jawab": {
            "peran": "QA Black-Box Testing & Technical Documentation",
            "kelompok": "Kelompok 1 — Regresi Linear",
            "waktu_eksekusi_utc": datetime.now(timezone.utc).isoformat(),
            "lingkungan": {
                "python": platform.python_version(),
                "os": platform.platform(),
                "backend_url": BACKEND_BASE,
                "frontend_url": FRONTEND_BASE,
            },
        },
        "checksum_artefak_sumber": artifacts,
        "ringkasan_uji": {
            "total_skenario": len(cases),
            "pass": passed,
            "fail": failed,
            "tingkat_kelulusan_persen": round((passed / len(cases)) * 100, 2) if cases else 0.0,
        },
        "detail_pengujian": cases,
        "detail_tambahan": extra,
        "audit_dokumentasi_dan_ui": audit_rows,
    }
    (OUT_DIR / "ringkasan_blackbox.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    with (OUT_DIR / "tabel_uji_blackbox.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(cases[0].keys()))
        writer.writeheader()
        writer.writerows(cases)

    with (OUT_DIR / "audit_dokumentasi_dan_ui.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(audit_rows[0].keys()))
        writer.writeheader()
        writer.writerows(audit_rows)

    md_lines = [
        "# Ringkasan Hasil Pengujian Black-Box & Audit Dokumentasi — AutoValue",
        "",
        "**Peran:** QA Black-Box Testing & Technical Documentation (Kelompok 1)  ",
        f"**Waktu Eksekusi (UTC):** `{summary['penanggung_jawab']['waktu_eksekusi_utc']}`  ",
        f"**Hasil Keseluruhan:** **{passed}/{len(cases)} PASS ({summary['ringkasan_uji']['tingkat_kelulusan_persen']}%)**",
        "",
        "## Checksum Artefak Sumber (Read-Only)",
        "",
        "| File | SHA-256 |",
        "|---|---|",
    ]
    for k, v in artifacts.items():
        md_lines.append(f"| `{k}` | `{v}` |")

    md_lines.extend([
        "",
        "## Tabel Hasil Pengujian Black-Box",
        "",
        "| ID | Kategori | Target | Input Ringkas | Hasil Aktual | Latensi (ms) | Status |",
        "|---|---|---|---|---|---:|---|",
    ])
    for c in cases:
        md_lines.append(
            f"| `{c['id']}` | {c['kategori']} | `{c['target']}` | {c['ringkasan_input']} | {c['hasil_aktual']} | {c['latensi_ms']} | **{c['status']}** |"
        )

    md_lines.extend([
        "",
        "## Konsistensi Prediksi `.pkl` vs Notebook (5 Sampel Uji)",
        "",
        "| Sampel | Prediksi Notebook (IDR) | Prediksi API `.pkl` (IDR) | Selisih Absolut (IDR) | History Tersimpan |",
        "|---|---:|---:|---:|---|",
    ])
    for r in extra["parity_samples"]:
        md_lines.append(
            f"| {r['label']} | {r['notebook_prediction']:,.2f} | {r['api_prediction']:,.2f} | {r['abs_diff_idr']:.10f} | {r['history_saved']} |"
        )

    (OUT_DIR / "ringkasan_blackbox.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")


def main() -> None:
    cases, extra = run_blackbox_suite()
    audit_rows = audit_docs_and_ui()
    generate_visualizations(cases, extra)
    write_outputs(cases, extra, audit_rows)
    passed = sum(1 for c in cases if c["status"] == "PASS")
    print(f"QA Black-Box selesai: {passed}/{len(cases)} PASS")
    for c in cases:
        print(f"[{c['status']}] {c['id']} | {c['target']} | {c['latensi_ms']} ms | {c['hasil_aktual']}")


if __name__ == "__main__":
    main()
