# -*- coding: utf-8 -*-
"""
Verifikasi Metrik Tersimpan AutoValue — Kontribusi Tahap 2
Tarisha Ramadhanty (NIM 2023520053), Machine Learning Evaluation Analyst.

Script ini HANYA membaca artefak yang sudah ada:
  - model/evaluation_metrics.json
  - model/model_metadata.json
  - dataset/processed/data_bersih.csv

Script ini TIDAK memuat model PKL, TIDAK memprediksi, TIDAK melatih ulang,
dan TIDAK menulis apa pun di luar folder evaluation/hasil_verifikasi/
dan evaluation/visualisasi/.

Perhitungan utama memakai pustaka standar Python. Matplotlib dipakai
hanya untuk visualisasi apabila tersedia; ketiadaannya hanya membuat
bagian grafik dilewati, bukan menggagalkan perhitungan numerik.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import random
import statistics
import sys
from pathlib import Path

# --------------------------------------------------------------------------
# Path relatif terhadap root repository (berjalan pada macOS dan Windows)
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
EVALUATION_FILE = ROOT / "model" / "evaluation_metrics.json"
METADATA_FILE = ROOT / "model" / "model_metadata.json"
DATASET_FILE = ROOT / "dataset" / "processed" / "data_bersih.csv"

OUT_DIR = ROOT / "evaluation" / "hasil_verifikasi"
FIG_DIR = ROOT / "evaluation" / "visualisasi"

SEED = 42
N_BOOTSTRAP = 2000
CONFIDENCE_LEVEL = 0.95
MIN_N_FOR_R2 = 5  # kelompok dengan n < 5 ditandai "bukti terbatas"

# Ekspektasi snapshot audit Tahap 1 (AUDIT_EVALUASI_MODEL_TARISHA.md Bagian C)
EXPECTED_TEST_ROWS = 122
EXPECTED_SUPPORTED_ROWS = 100
EXPECTED_UNSUPPORTED_ROWS = 22

CATEGORICAL = ["brand", "model", "transmission", "location"]


# --------------------------------------------------------------------------
# Utilitas numerik (pustaka standar)
# --------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def quantile_linear(values: list[float], q: float) -> float:
    """Kuantil dengan interpolasi linear (setara metode default NumPy)."""
    if not values:
        raise ValueError("kuantil tidak terdefinisi untuk data kosong")
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    position = q * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[int(position)])
    fraction = position - lower
    return float(ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction)


def regression_metrics(
    actuals: list[float], predictions: list[float]
) -> dict:
    """R2, MAE, RMSE, median |error|, rata-rata residual, dan SSE."""
    n = len(actuals)
    if n == 0 or len(predictions) != n:
        raise ValueError("pasangan actual-predicted tidak valid")
    residuals = [a - p for a, p in zip(actuals, predictions)]
    abs_errors = [abs(r) for r in residuals]
    sse = sum(r * r for r in residuals)
    mae = sum(abs_errors) / n
    rmse = math.sqrt(sse / n)

    mean_actual = sum(actuals) / n
    ss_tot = sum((a - mean_actual) ** 2 for a in actuals)
    if n < 2 or ss_tot == 0.0:
        r2 = None
    else:
        r2 = 1.0 - sse / ss_tot

    return {
        "n": n,
        "r2": r2,
        "mae": mae,
        "rmse": rmse,
        "median_absolute_error": statistics.median(abs_errors),
        "mean_residual_actual_minus_predicted": sum(residuals) / n,
        "sse": sse,
    }


def pearson_correlation(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 2:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den_x = sum((x - mx) ** 2 for x in xs)
    den_y = sum((y - my) ** 2 for y in ys)
    if den_x == 0.0 or den_y == 0.0:
        return None
    return num / math.sqrt(den_x * den_y)


def compare_metric(name: str, recomputed: float, stored: float,
                   abs_tol: float, rel_tol: float) -> dict:
    abs_diff = abs(recomputed - stored)
    rel_diff = abs_diff / abs(stored) if stored != 0 else abs_diff
    passed = abs_diff <= abs_tol or abs_diff <= rel_tol * max(abs(stored), 1e-300)
    return {
        "pemeriksaan": name,
        "nilai_hitung_ulang": recomputed,
        "nilai_artefak_asli": stored,
        "selisih_absolut": abs_diff,
        "selisih_relativ": rel_diff,
        "toleransi_absolut": abs_tol,
        "toleransi_relativ": rel_tol,
        "status": "PASS" if passed else "FAIL",
    }


def metrics_for_group(records: list[dict]) -> dict:
    """Metrik kelompok; R2 hanya dilaporkan bila n>=5 dan varians > 0."""
    actuals = [r["actual"] for r in records]
    predictions = [r["predicted"] for r in records]
    base = regression_metrics(actuals, predictions)
    n = base["n"]
    mean_actual = sum(actuals) / n if n else 0.0
    ss_tot = sum((a - mean_actual) ** 2 for a in actuals) if n else 0.0

    if n < MIN_N_FOR_R2:
        r2_value = None
        catatan_r2 = "R2 tidak dilaporkan: jumlah observasi kurang dari 5 (bukti terbatas)."
    elif ss_tot == 0.0:
        r2_value = None
        catatan_r2 = "R2 tidak terdefinisi: varians harga aktual nol."
    else:
        r2_value = base["r2"]
        catatan_r2 = ""

    return {
        "n": n,
        "r2": r2_value,
        "mae": base["mae"] if n else None,
        "rmse": base["rmse"] if n else None,
        "median_absolute_error": base["median_absolute_error"] if n else None,
        "mean_residual_actual_minus_predicted": base[
            "mean_residual_actual_minus_predicted"
        ] if n else None,
        "catatan_r2": catatan_r2,
        # n >= 5 hanya berarti memenuhi ambang pelaporan awal script ini;
        # label ini BUKAN pernyataan kecukupan statistik otomatis.
        "status_bukti": "memenuhi_ambang_pelaporan" if n >= MIN_N_FOR_R2 else "bukti_terbatas",
    }


def format_idr(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def format_juta(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value / 1e6:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


# --------------------------------------------------------------------------
# Pemuatan sumber
# --------------------------------------------------------------------------
def load_sources() -> tuple[dict, dict, list[dict]]:
    evaluation = json.loads(EVALUATION_FILE.read_text(encoding="utf-8"))
    metadata = json.loads(METADATA_FILE.read_text(encoding="utf-8"))
    with DATASET_FILE.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    return evaluation, metadata, rows


# --------------------------------------------------------------------------
# Analisis utama yang mengembalikan struktur hasil untuk JSON/Markdown/grafik
# --------------------------------------------------------------------------
def run_analysis() -> dict:
    evaluation, metadata, dataset_rows = load_sources()
    visualization = evaluation["visualization"]
    pairs_raw = visualization["actual_vs_predicted"]

    pairs = [
        {
            "actual": float(p["actual"]),
            "predicted": float(p["predicted"]),
            "residual": float(p["actual"]) - float(p["predicted"]),
            "source_record_hash": p.get("source_record_hash", ""),
        }
        for p in pairs_raw
    ]
    actuals_all = [p["actual"] for p in pairs]
    predictions_all = [p["predicted"] for p in pairs]

    checks: list[dict] = []

    # --- B.1 Verifikasi metrik testing dari pasangan tersimpan -------------
    recomputed_test = regression_metrics(actuals_all, predictions_all)
    stored_test = evaluation["test"]
    checks.append(compare_metric(
        "R2 testing (122 pasangan tersimpan)", recomputed_test["r2"],
        float(stored_test["r2"]), abs_tol=1e-9, rel_tol=1e-9))
    checks.append(compare_metric(
        "MAE testing (IDR)", recomputed_test["mae"],
        float(stored_test["mae"]), abs_tol=1e-4, rel_tol=1e-9))
    checks.append(compare_metric(
        "RMSE testing (IDR)", recomputed_test["rmse"],
        float(stored_test["rmse"]), abs_tol=1e-4, rel_tol=1e-9))

    checks.append({
        "pemeriksaan": "Jumlah pasangan testing tersimpan",
        "nilai_hitung_ulang": len(pairs),
        "nilai_artefak_asli": EXPECTED_TEST_ROWS,
        "selisih_absolut": abs(len(pairs) - EXPECTED_TEST_ROWS),
        "selisih_relativ": abs(len(pairs) - EXPECTED_TEST_ROWS) / EXPECTED_TEST_ROWS,
        "toleransi_absolut": 0,
        "toleransi_relativ": 0,
        "status": "PASS" if len(pairs) == EXPECTED_TEST_ROWS else "FAIL",
    })

    # Histogram residual tersimpan harus berjumlah sama dengan n testing.
    histogram_total = sum(int(b["count"]) for b in visualization["residual_histogram"])
    checks.append({
        "pemeriksaan": "Total hitungan histogram residual tersimpan",
        "nilai_hitung_ulang": histogram_total,
        "nilai_artefak_asli": len(pairs),
        "selisih_absolut": abs(histogram_total - len(pairs)),
        "selisih_relativ": 0.0 if histogram_total == len(pairs) else 1.0,
        "toleransi_absolut": 0,
        "toleransi_relativ": 0,
        "status": "PASS" if histogram_total == len(pairs) else "FAIL",
    })

    # Prediksi nonpositif: definisi notebook memakai predicted <= 0.
    recomputed_negative = sum(1 for p in predictions_all if p <= 0)
    checks.append({
        "pemeriksaan": "Jumlah prediksi nonpositif (predicted <= 0)",
        "nilai_hitung_ulang": recomputed_negative,
        "nilai_artefak_asli": int(visualization["negative_predictions"]),
        "selisih_absolut": abs(recomputed_negative - int(visualization["negative_predictions"])),
        "selisih_relativ": 0.0,
        "toleransi_absolut": 0,
        "toleransi_relativ": 0,
        "status": "PASS" if recomputed_negative == visualization["negative_predictions"] else "FAIL",
    })

    # Kuantil |error| dan korelasi |residual| vs fitted (Cell [37]/[40]).
    abs_errors_all = [abs(p["residual"]) for p in pairs]
    stored_quantiles = visualization["absolute_error_quantiles"]
    for q_label, q in (("0.5", 0.5), ("0.9", 0.9), ("0.95", 0.95)):
        checks.append(compare_metric(
            f"Kuantil |error| {q_label} (IDR)",
            quantile_linear(abs_errors_all, q),
            float(stored_quantiles[q_label]), abs_tol=1e-4, rel_tol=1e-9))

    recomputed_corr = pearson_correlation(abs_errors_all, predictions_all)
    if recomputed_corr is not None:
        checks.append(compare_metric(
            "Korelasi |residual| vs fitted",
            recomputed_corr,
            float(visualization["residual_fitted_abs_correlation"]),
            abs_tol=1e-9, rel_tol=1e-9))

    # Verifikasi aritmetika mean/std CV tersimpan (std populasi, ddof=0,
    # sesuai values.std() pada notebook).
    cv_checks = []
    for config_name, config in evaluation["cross_validation"].items():
        for metric in ("r2", "mae", "rmse"):
            folds = [float(v) for v in config[f"fold_{metric}"]]
            mean_recomputed = sum(folds) / len(folds)
            std_recomputed = statistics.pstdev(folds)
            cv_checks.append(compare_metric(
                f"CV {config_name}: mean {metric}",
                mean_recomputed, float(config[f"mean_{metric}"]),
                abs_tol=1e-4, rel_tol=1e-9))
            cv_checks.append(compare_metric(
                f"CV {config_name}: std {metric}",
                std_recomputed, float(config[f"std_{metric}"]),
                abs_tol=1e-4, rel_tol=1e-9))
    checks.extend(cv_checks)

    # --- B.3 Pemetaan observasi via source_record_hash ---------------------
    rows_by_hash: dict[str, dict] = {}
    duplicate_hashes_in_csv = 0
    for row in dataset_rows:
        key = row["source_record_hash"]
        if key in rows_by_hash:
            duplicate_hashes_in_csv += 1
        rows_by_hash[key] = row

    reproducibility = metadata.get("reproducibility", {})
    train_hashes = list(reproducibility.get("train_hashes", []))
    test_hashes = list(reproducibility.get("test_hashes", []))
    pair_hashes = [p["source_record_hash"] for p in pairs]

    mismatches: dict[str, int] = {
        "hash_tidak_ada_di_test_hashes_metadata": sum(
            1 for h in pair_hashes if h not in set(test_hashes)),
        "hash_tidak_ada_di_csv": sum(
            1 for h in pair_hashes if h not in rows_by_hash),
        "harga_tidak_cocok_csv_vs_pasangan": 0,
        "hash_kosong_pada_pasangan": sum(1 for h in pair_hashes if not h),
    }
    for pair in pairs:
        row = rows_by_hash.get(pair["source_record_hash"])
        if row is not None:
            if float(row["price"]) != pair["actual"]:
                mismatches["harga_tidak_cocok_csv_vs_pasangan"] += 1

    mapping_verified = (
        duplicate_hashes_in_csv == 0
        and len(train_hashes) == 487
        and len(test_hashes) == EXPECTED_TEST_ROWS
        and set(pair_hashes) == set(test_hashes)
        and mismatches["hash_tidak_ada_di_csv"] == 0
        and mismatches["harga_tidak_cocok_csv_vs_pasangan"] == 0
        and mismatches["hash_kosong_pada_pasangan"] == 0
    )

    # Gabungkan identitas CSV hanya bila pemetaan terverifikasi penuh.
    enriched: list[dict] = []
    for pair in pairs:
        record = dict(pair)
        if mapping_verified:
            row = rows_by_hash[pair["source_record_hash"]]
            record.update({
                "brand": row["brand"],
                "model": row["model"],
                "production_year": int(float(row["production_year"])),
                "mileage": int(float(row["mileage"])),
                "transmission": row["transmission"],
                "location": row["location"],
                "vehicle_group": row["vehicle_group"],
            })
        enriched.append(record)

    # Aturan dukungan API (notebook Cell [37] dan ml_service.py:53-67):
    # semua kategori dikenal training DAN model termasuk model training
    # untuk brand baris tersebut. Himpunan training diturunkan dari
    # train_hashes metadata yang digabungkan ke data_bersih.csv.
    coverage = {
        "metode_pemetaan": (
            "Gabungan source_record_hash pada visualization.actual_vs_predicted "
            "dengan source_record_hash pada data_bersih.csv; himpunan training "
            "diturunkan dari reproducibility.train_hashes. Urutan baris CSV "
            "tidak dipakai dan harga tidak dipakai sebagai kunci gabungan."
        ),
        "pemetaan_terverifikasi": bool(mapping_verified),
        "ketidakcocokan": mismatches,
        "hash_ganda_di_csv": duplicate_hashes_in_csv,
        "jumlah_hash_test_metadata": len(test_hashes),
        "jumlah_hash_training_metadata": len(train_hashes),
    }

    coverage_groups: dict[str, dict] = {}
    if mapping_verified:
        training_rows = [rows_by_hash[h] for h in train_hashes]
        training_categories = {
            name: {r[name] for r in training_rows} for name in CATEGORICAL
        }
        training_brand_models: dict[str, set[str]] = {}
        for r in training_rows:
            training_brand_models.setdefault(r["brand"], set()).add(r["model"])

        # Cross-check dengan supported_categories + brand_models metadata.
        meta_supported = metadata.get("supported_categories", {})
        meta_brand_models = metadata.get("brand_models", {})
        agreement = 0
        for record in enriched:
            by_training_hashes = all(
                record[name] in training_categories[name] for name in CATEGORICAL
            ) and record["model"] in training_brand_models.get(record["brand"], set())

            by_metadata = all(
                record[name] in set(meta_supported.get(name, []))
                for name in CATEGORICAL
            ) and record["model"] in set(meta_brand_models.get(record["brand"], []))

            record["supported_by_api"] = bool(by_training_hashes)
            record["status_api"] = (
                "Didukung API" if by_training_hashes else "Tidak didukung API"
            )
            if by_training_hashes == by_metadata:
                agreement += 1

        coverage["persetujuan_dua_sumber_aturan_dukungan"] = {
            "observasi_disepakati": agreement,
            "dari": len(enriched),
            "sumber_pertama": "train_hashes gabung data_bersih.csv (aturan notebook Cell [37])",
            "sumber_kedua": "supported_categories + brand_models pada model_metadata.json (aturan ml_service.py)",
        }

        supported_records = [r for r in enriched if r["supported_by_api"]]
        unsupported_records = [r for r in enriched if not r["supported_by_api"]]
        coverage_groups = {
            "seluruh_testing": metrics_for_group(enriched),
            "didukung_api": metrics_for_group(supported_records),
            "tidak_didukung_api": metrics_for_group(unsupported_records),
        }

        checks.append({
            "pemeriksaan": "Jumlah observasi didukung API (hitung ulang)",
            "nilai_hitung_ulang": len(supported_records),
            "nilai_artefak_asli": int(
                evaluation["deployment_support"]["supported_test_rows"]),
            "selisih_absolut": abs(
                len(supported_records)
                - int(evaluation["deployment_support"]["supported_test_rows"])),
            "selisih_relativ": 0.0,
            "toleransi_absolut": 0,
            "toleransi_relativ": 0,
            "status": "PASS" if len(supported_records) == int(
                evaluation["deployment_support"]["supported_test_rows"]) else "FAIL",
        })
        checks.append(compare_metric(
            "MAE subset didukung API (IDR)",
            coverage_groups["didukung_api"]["mae"],
            float(evaluation["deployment_support"]["supported_test_metrics"]["mae"]),
            abs_tol=1e-4, rel_tol=1e-9))
        checks.append(compare_metric(
            "RMSE subset didukung API (IDR)",
            coverage_groups["didukung_api"]["rmse"],
            float(evaluation["deployment_support"]["supported_test_metrics"]["rmse"]),
            abs_tol=1e-4, rel_tol=1e-9))
        checks.append(compare_metric(
            "R2 subset didukung API",
            coverage_groups["didukung_api"]["r2"],
            float(evaluation["deployment_support"]["supported_test_metrics"]["r2"]),
            abs_tol=1e-9, rel_tol=1e-9))
    else:
        coverage["alasan_analisis_tergantung_pemetaan_dilewati"] = (
            "Pemetaan hash tidak terverifikasi penuh; analisis B.3 subset, "
            "B.4 per merek/transmisi/status, identitas B.5, dan bootstrap "
            "berbasis kelompok tidak dihasilkan."
        )

    # --- B.2 Analisis generalisasi dari metrik asli tersimpan --------------
    train_m = evaluation["train"]
    test_m = evaluation["test"]
    baseline_m = evaluation["baseline"]

    def pct_increase(new: float, reference: float) -> float:
        return (new - reference) / reference * 100.0

    def pct_reduction(new: float, reference: float) -> float:
        return (reference - new) / reference * 100.0

    generalization = {
        "selisih_r2_training_minus_testing": float(train_m["r2"]) - float(test_m["r2"]),
        "persentase_kenaikan_mae_testing_terhadap_training": pct_increase(
            float(test_m["mae"]), float(train_m["mae"])),
        "persentase_kenaikan_rmse_testing_terhadap_training": pct_increase(
            float(test_m["rmse"]), float(train_m["rmse"])),
        "persentase_penurunan_mae_testing_terhadap_baseline": pct_reduction(
            float(test_m["mae"]), float(baseline_m["mae"])),
        "persentase_penurunan_rmse_testing_terhadap_baseline": pct_reduction(
            float(test_m["rmse"]), float(baseline_m["rmse"])),
        "catatan": (
            "Persentase adalah aritmetika turunan dari metrik asli tersimpan. "
            "Kesenjangan training-testing dibaca sebagai indikasi gap "
            "generalisasi; script ini tidak menyimpulkan overfitting secara "
            "definitif hanya dari kesenjangan tersebut."
        ),
    }

    cv_analysis = {}
    for config_name, config in evaluation["cross_validation"].items():
        fold_r2 = [float(v) for v in config["fold_r2"]]
        fold_rmse = [float(v) for v in config["fold_rmse"]]
        fold_mae = [float(v) for v in config["fold_mae"]]
        worst_r2_idx = min(range(len(fold_r2)), key=lambda i: fold_r2[i])
        worst_rmse_idx = max(range(len(fold_rmse)), key=lambda i: fold_rmse[i])
        cv_analysis[config_name] = {
            "n_fold": len(fold_r2),
            "mean_r2": float(config["mean_r2"]),
            "std_r2": float(config["std_r2"]),
            "mean_mae": float(config["mean_mae"]),
            "mean_rmse": float(config["mean_rmse"]),
            "std_rmse": float(config["std_rmse"]),
            "koefisien_variasi_rmse_persen": (
                float(config["std_rmse"]) / float(config["mean_rmse"]) * 100.0
                if float(config["mean_rmse"]) != 0 else None),
            "r2_fold_min": min(fold_r2),
            "r2_fold_max": max(fold_r2),
            "r2_rentang": max(fold_r2) - min(fold_r2),
            "rmse_fold_min": min(fold_rmse),
            "rmse_fold_max": max(fold_rmse),
            "rmse_rentang": max(fold_rmse) - min(fold_rmse),
            "mae_fold_min": min(fold_mae),
            "mae_fold_max": max(fold_mae),
            "fold_r2_terendah": worst_r2_idx + 1,
            "fold_rmse_tertinggi": worst_rmse_idx + 1,
        }

    # --- B.4 Analisis error per kelompok -----------------------------------
    group_rows: list[dict] = []

    def add_group(jenis: str, nama: str, records: list[dict]) -> None:
        m = metrics_for_group(records)
        group_rows.append({
            "jenis_kelompok": jenis,
            "nama_kelompok": nama,
            "n": m["n"],
            "r2": m["r2"],
            "mae_idr": m["mae"],
            "rmse_idr": m["rmse"],
            "median_absolute_error_idr": m["median_absolute_error"],
            "mean_residual_idr": m["mean_residual_actual_minus_predicted"],
            "status_bukti": m["status_bukti"],
            "catatan": m["catatan_r2"],
        })

    # Segmen harga tercile dari harga aktual testing (kuantil linear).
    cut1 = quantile_linear(actuals_all, 1.0 / 3.0)
    cut2 = quantile_linear(actuals_all, 2.0 / 3.0)
    price_segments = {
        "Tercile bawah": [r for r in enriched if r["actual"] <= cut1],
        "Tercile tengah": [r for r in enriched if cut1 < r["actual"] <= cut2],
        "Tercile atas": [r for r in enriched if r["actual"] > cut2],
    }
    price_segment_bounds = {
        "batas_kuantil_1_3_idr": cut1,
        "batas_kuantil_2_3_idr": cut2,
        "minimum_aktual_idr": min(actuals_all),
        "maksimum_aktual_idr": max(actuals_all),
        "metode": (
            "Kuantil pada harga aktual 122 observasi testing dengan "
            "interpolasi linear; kelompok bawah: aktual <= batas 1/3; "
            "tengah: batas 1/3 < aktual <= batas 2/3; atas: aktual > batas 2/3. "
            "Jumlah per kelompok dapat tidak persis sama karena nilai tercile "
            "terinterpolasi dan adanya harga yang sama."
        ),
        "jumlah_per_kelompok": {k: len(v) for k, v in price_segments.items()},
    }
    for seg_name, seg_records in price_segments.items():
        # Label segmen diberi label jenis dengan batas agar CSV tetap jelas.
        add_group("segmen_harga", seg_name, seg_records)

    if mapping_verified:
        add_group("utama", "Seluruh testing", enriched)
        for brand in sorted({r["brand"] for r in enriched}):
            add_group("merek", brand, [r for r in enriched if r["brand"] == brand])
        for transmission in sorted({r["transmission"] for r in enriched}):
            add_group("transmisi", transmission,
                      [r for r in enriched if r["transmission"] == transmission])
        for status in ("Didukung API", "Tidak didukung API"):
            add_group("dukungan_api", status,
                      [r for r in enriched if r["status_api"] == status])
    else:
        add_group("utama", "Seluruh testing", enriched)

    # --- B.5 Error ekstrem dan sensitivitas --------------------------------
    total_sse = recomputed_test["sse"]
    by_abs_desc = sorted(pairs, key=lambda r: abs(r["residual"]), reverse=True)
    by_abs_asc = sorted(pairs, key=lambda r: abs(r["residual"]))

    hash_to_record = {r["source_record_hash"]: r for r in enriched} if mapping_verified else {}

    def extreme_row(rank: int, category: str, record: dict) -> dict:
        enriched_record = hash_to_record.get(record["source_record_hash"], {})
        segmen = None
        if record["actual"] <= cut1:
            segmen = "Tercile bawah"
        elif record["actual"] <= cut2:
            segmen = "Tercile tengah"
        else:
            segmen = "Tercile atas"
        return {
            "kategori": category,
            "peringkat": rank,
            "source_record_hash": record["source_record_hash"],
            "brand": enriched_record.get("brand"),
            "model": enriched_record.get("model"),
            "production_year": enriched_record.get("production_year"),
            "mileage": enriched_record.get("mileage"),
            "transmission": enriched_record.get("transmission"),
            "location": enriched_record.get("location"),
            "status_api": enriched_record.get("status_api"),
            "segmen_harga": segmen,
            "harga_aktual_idr": record["actual"],
            "harga_prediksi_idr": record["predicted"],
            "residual_idr": record["residual"],
            "absolute_error_idr": abs(record["residual"]),
            "kontribusi_sse_persen": (
                record["residual"] ** 2 / total_sse * 100.0 if total_sse else None),
        }

    extremes = (
        [extreme_row(i + 1, "terbesar", r) for i, r in enumerate(by_abs_desc[:5])]
        + [extreme_row(i + 1, "terkecil", r) for i, r in enumerate(by_abs_asc[:5])]
    )
    top5_sse_share = (
        sum(r["residual"] ** 2 for r in by_abs_desc[:5]) / total_sse * 100.0
        if total_sse else None)

    sensitivity = []
    removed_hashes: set[str] = set()
    for k in range(0, 6):
        if k > 0:
            removed_hashes.add(by_abs_desc[k - 1]["source_record_hash"])
        remaining = [p for p in pairs if p["source_record_hash"] not in removed_hashes]
        m = regression_metrics([p["actual"] for p in remaining],
                               [p["predicted"] for p in remaining])
        sensitivity.append({
            "jumlah_error_terbesar_dikeluarkan": k,
            "n_tersisa": m["n"],
            "r2": m["r2"],
            "mae": m["mae"],
            "rmse": m["rmse"],
            "catatan": (
                "Seluruh testing (referensi)" if k == 0 else
                f"Mengeluarkan {k} observasi error absolut terbesar secara kumulatif "
                "dari perhitungan metrik; bukan dataset baru dan bukan metrik utama."
            ),
        })

    # --- B.6 Bootstrap kondisional -----------------------------------------
    # Resampling kelompok bila identitas kelompok terverifikasi; bila setiap
    # kelompok hanya berisi satu observasi testing, resampling kelompok
    # secara matematis setara dengan resampling per observasi.
    group_members: dict[str, list[int]] = {}
    if mapping_verified:
        for idx, record in enumerate(enriched):
            group_members.setdefault(record["vehicle_group"], []).append(idx)
    else:
        for idx in range(len(pairs)):
            group_members[f"__row_{idx}"] = [idx]

    group_keys = list(group_members.keys())
    group_sizes = [len(v) for v in group_members.values()]

    rng = random.Random(SEED)
    boot_r2: list[float] = []
    boot_mae: list[float] = []
    boot_rmse: list[float] = []
    invalid_r2_replicates = 0

    for _ in range(N_BOOTSTRAP):
        sampled_indices: list[int] = []
        for _ in range(len(group_keys)):
            sampled_indices.extend(group_members[rng.choice(group_keys)])
        sampled_actuals = [pairs[i]["actual"] for i in sampled_indices]
        sampled_predictions = [pairs[i]["predicted"] for i in sampled_indices]
        m = regression_metrics(sampled_actuals, sampled_predictions)
        boot_mae.append(m["mae"])
        boot_rmse.append(m["rmse"])
        if m["r2"] is None:
            invalid_r2_replicates += 1
        else:
            boot_r2.append(m["r2"])

    alpha_low = (1.0 - CONFIDENCE_LEVEL) / 2.0
    alpha_high = 1.0 - alpha_low

    def percentile_interval(values: list[float]) -> dict:
        return {
            "batas_bawah": quantile_linear(values, alpha_low),
            "batas_atas": quantile_linear(values, alpha_high),
            "n_replikasi_valid": len(values),
        }

    bootstrap = {
        "metode": "percentile bootstrap",
        "jumlah_iterasi": N_BOOTSTRAP,
        "random_seed": SEED,
        "confidence_level": CONFIDENCE_LEVEL,
        "unit_resampling": (
            "kelompok vehicle_group dari data_bersih.csv via source_record_hash"
            if mapping_verified else "observasi (pemetaan kelompok tidak terverifikasi)"
        ),
        "jumlah_kelompok": len(group_keys),
        "ukuran_kelompok_maksimum": max(group_sizes) if group_sizes else 0,
        "semua_kelompok_tunggal": all(s == 1 for s in group_sizes),
        "catatan_kelompok_tunggal": (
            "Seluruh kelompok testing berisi satu observasi, sehingga "
            "resampling kelompok setara dengan resampling per observasi. "
            "Keterbatasan ini dilaporkan apa adanya."
            if all(s == 1 for s in group_sizes) else
            "Terdapat kelompok berukuran >1; resampling dilakukan per kelompok."
        ),
        "replikasi_r2_tidak_valid": invalid_r2_replicates,
        "penanganan_r2_tidak_valid": (
            "Replikasi dengan SS_tot = 0 (varians harga aktual nol) tidak "
            "memiliki R2 terdefinisi; replikasi tersebut dikeluarkan dari "
            "distribusi R2 bootstrap dan jumlahnya dilaporkan."
        ),
        "interval_r2": percentile_interval(boot_r2),
        "interval_mae_idr": percentile_interval(boot_mae),
        "interval_rmse_idr": percentile_interval(boot_rmse),
        "interpretasi": (
            "Interval bersifat kondisional terhadap model yang sudah dilatih "
            "dan sampel testing yang tersedia, dengan asumsi resampling "
            "observasi/kelompok sebagaimana di atas. Interval ini bukan "
            "prediction interval bagi harga satu kendaraan, dan tidak "
            "mencakup ketidakpastian retraining, pemilihan split berbeda, "
            "maupun perubahan distribusi pasar."
        ),
    }

    # --- Struktur hasil -----------------------------------------------------
    n_pass = sum(1 for c in checks if c["status"] == "PASS")
    n_fail = len(checks) - n_pass

    not_done: list[str] = [
        "Metrik training dan baseline tidak dihitung ulang oleh script ini "
        "(memerlukan data training dan pelatihan); nilai keduanya dikutip "
        "dari artefak asli dan hanya dibandingkan secara aritmetika.",
        "Fold-level cross-validation tidak dijalankan ulang; script ini "
        "hanya memverifikasi mean/std dari fold metrics yang tersimpan dan "
        "menganalisis variasi antar-fold tersebut.",
        "Rank, condition number, dan koefisien (model_metadata.json) tidak "
        "dihitung ulang karena memerlukan matriks transformasi hasil "
        "pipeline; nilai tersebut dikutip dari artefak asli.",
        "Interval prediksi individual belum dikalibrasi pada proyek "
        "(interval.status pada artefak asli tetap null) dan tidak dibuat "
        "oleh script ini.",
        "Tidak ada prediction memakai PKL dan tidak ada retraining pada "
        "script ini.",
    ]
    if not mapping_verified:
        not_done.append(
            "Analisis yang membutuhkan pemetaan identitas (subset API, "
            "per merek/transmisi, identitas error ekstrem) belum dapat "
            "dilakukan karena pemetaan hash tidak terverifikasi penuh."
        )

    result = {
        "script": {
            "nama_file": "evaluation/verifikasi_metrik_tersimpan.py",
            "penanggung_jawab": "Tarisha Ramadhanty (NIM 2023520053)",
            "peran": "Machine Learning Evaluation Analyst",
            "versi_python": sys.version.split()[0],
            "platform": platform.platform(),
        },
        "sumber_data": {
            "evaluation_metrics": {
                "path": "model/evaluation_metrics.json",
                "sha256": sha256_file(EVALUATION_FILE),
            },
            "model_metadata": {
                "path": "model/model_metadata.json",
                "sha256": sha256_file(METADATA_FILE),
            },
            "data_bersih": {
                "path": "dataset/processed/data_bersih.csv",
                "sha256": sha256_file(DATASET_FILE),
                "jumlah_baris_csv": len(dataset_rows),
            },
        },
        "metode": {
            "definisi_residual": "residual = harga aktual - harga prediksi",
            "toleransi_verifikasi_metrik": {
                "r2": {"absolut": 1e-9, "relatif": 1e-9},
                "mae_rmse_idr": {"absolut": 1e-4, "relatif": 1e-9},
                "keterangan": "PASS bila selisih <= toleransi absolut ATAU <= toleransi relatif x |nilai artefak|.",
            },
            "kuantil": "interpolasi linear pada posisi q*(n-1)",
            "standar_deviasi_cv": "standar deviasi populasi (ddof=0) untuk memverifikasi std tersimpan",
            "kelompok_bukti_terbatas": f"n < {MIN_N_FOR_R2}",
        },
        "hasil_evaluasi_asli_proyek": {
            "train": evaluation["train"],
            "test": evaluation["test"],
            "baseline": evaluation["baseline"],
            "cross_validation": evaluation["cross_validation"],
            "deployment_support_asli": evaluation["deployment_support"],
            "design_matrix_asli": visualization.get("design_matrix"),
            "interval_asli": evaluation.get("interval"),
            "keterangan": (
                "Nilai pada blok ini disalin apa adanya dari artefak proyek "
                "untuk pembanding. Blok ini bukan hasil hitung ulang script."
            ),
        },
        "verifikasi_ulang": {
            "metrik_testing_hitung_ulang": {
                "n": recomputed_test["n"],
                "r2": recomputed_test["r2"],
                "mae": recomputed_test["mae"],
                "rmse": recomputed_test["rmse"],
                "median_absolute_error": recomputed_test["median_absolute_error"],
                "mean_residual_actual_minus_predicted": recomputed_test[
                    "mean_residual_actual_minus_predicted"],
            },
            "pemeriksaan": checks,
            "jumlah_pass": n_pass,
            "jumlah_fail": n_fail,
            "status_keseluruhan": "PASS" if n_fail == 0 else "FAIL",
        },
        "analisis_tambahan_tarisha": {
            "generalisasi": generalization,
            "variasi_cross_validation": cv_analysis,
            "pemetaan_dan_cakupan_api": coverage,
            "cakupan_api_per_kelompok": coverage_groups,
            "batas_segmen_harga_tercile": price_segment_bounds,
            "error_ekstrem": {
                "kontribusi_sse_5_terbesar_persen": top5_sse_share,
                "daftar": extremes,
            },
            "sensitivitas_mengeluarkan_error_terbesar": sensitivity,
            "bootstrap": bootstrap,
        },
        "error_per_grup": group_rows,
        "belum_dapat_dilakukan_atau_tidak_dikerjakan_script_ini": not_done,
    }
    return result


# --------------------------------------------------------------------------
# Visualisasi (Matplotlib bila tersedia)
# --------------------------------------------------------------------------
def make_charts(result: dict) -> list[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # pragma: no cover - lingkungan tanpa matplotlib
        return []

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    created: list[str] = []

    navy = "#1B3A5C"
    teal = "#1F8A70"
    slate = "#5B6B7A"
    rust = "#B4552D"
    light = "#D9E2EC"
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.dpi": 150,
    })

    def add_source(fig: plt.Figure, text: str) -> None:
        fig.text(0.01, 0.005, text, fontsize=7.5, color="#52606D", ha="left")

    original = result["hasil_evaluasi_asli_proyek"]
    extra = result["analisis_tambahan_tarisha"]
    groups = result["error_per_grup"]

    # 01 ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    labels = ["Training", "Testing", "Baseline"]
    r2_values = [original["train"]["r2"], original["test"]["r2"], original["baseline"]["r2"]]
    bars = axes[0].bar(labels, r2_values, color=[slate, navy, rust], edgecolor="white")
    axes[0].axhline(0.0, color="#102A43", linewidth=0.9)
    axes[0].set_ylim(-0.20, 1.02)
    axes[0].set_ylabel("R²")
    axes[0].set_title("R²: training, testing, baseline")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].set_axisbelow(True)
    for bar, value in zip(bars, r2_values):
        axes[0].text(bar.get_x() + bar.get_width() / 2,
                     value + (0.03 if value >= 0 else -0.055),
                     f"{value:.4f}", ha="center", va="bottom" if value >= 0 else "top",
                     fontsize=9, fontweight="bold")
    axes[0].text(0.01, 0.03, "n: 487 / 122 / 122", transform=axes[0].transAxes,
                 fontsize=8.5, color="#334E68")

    x = range(3)
    width = 0.36
    mae_jt = [original[k]["mae"] / 1e6 for k in ("train", "test", "baseline")]
    rmse_jt = [original[k]["rmse"] / 1e6 for k in ("train", "test", "baseline")]
    axes[1].bar([i - width / 2 for i in x], mae_jt, width=width, color=teal, label="MAE")
    axes[1].bar([i + width / 2 for i in x], rmse_jt, width=width, color=navy, label="RMSE")
    axes[1].set_xticks(list(x), labels)
    axes[1].set_ylim(0, 79)  # ruang atas agar label RMSE baseline (70,5) tidak menyentuh batas
    axes[1].set_ylabel("Error (juta Rupiah)")
    axes[1].set_title("MAE dan RMSE (juta Rupiah)")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].set_axisbelow(True)
    axes[1].legend(frameon=False, loc="upper left")
    for i, (a, b) in enumerate(zip(mae_jt, rmse_jt)):
        axes[1].text(i - width / 2, a + 1.2, f"{a:,.1f}".replace(",", "."), ha="center", fontsize=8)
        axes[1].text(i + width / 2, b + 1.2, f"{b:,.1f}".replace(",", "."), ha="center", fontsize=8)
    fig.suptitle("Perbandingan Metrik Training, Testing, dan Baseline", fontsize=13, fontweight="bold")
    add_source(fig, "Sumber: metrik asli pada model/evaluation_metrics.json. R² dipisahkan dari MAE/RMSE karena skala berbeda.")
    fig.tight_layout(rect=[0, 0.05, 1, 0.93])
    path = FIG_DIR / "01_perbandingan_metrik.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    created.append(path.name)

    # 02 ------------------------------------------------------------------
    coverage_groups = extra.get("cakupan_api_per_kelompok", {})
    if coverage_groups:
        fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.0))
        supported_n = coverage_groups["didukung_api"]["n"]
        unsupported_n = coverage_groups["tidak_didukung_api"]["n"]
        total_n = coverage_groups["seluruh_testing"]["n"]
        axes[0].barh(["Testing"], [supported_n], color=teal, height=0.45)
        axes[0].barh(["Testing"], [unsupported_n], left=[supported_n], color=rust, height=0.45)
        axes[0].set_xlim(0, total_n + 58)  # ruang kanan untuk keterangan kelompok tidak didukung
        axes[0].set_xlabel("Jumlah observasi")
        axes[0].set_title("Komposisi test set (n=122)")
        axes[0].text(supported_n / 2, 0, f"Didukung API\n{supported_n} ({supported_n/total_n*100:.1f}%)",
                     ha="center", va="center", color="white", fontsize=9, fontweight="bold")
        axes[0].text(supported_n + unsupported_n / 2, 0, f"{unsupported_n}",
                     ha="center", va="center", color="white", fontsize=10, fontweight="bold")
        axes[0].text(total_n + 2, 0,
                     f"Tidak didukung API\n{unsupported_n} observasi ({unsupported_n/total_n*100:.1f}%)",
                     ha="left", va="center", color=rust, fontsize=9, fontweight="bold")
        axes[0].grid(axis="x", alpha=0.25)

        cov_labels = [
            f"Seluruh\ntesting\n(n={coverage_groups['seluruh_testing']['n']})",
            f"Didukung\nAPI\n(n={coverage_groups['didukung_api']['n']})",
            f"Tidak\ndidukung\n(n={coverage_groups['tidak_didukung_api']['n']})",
        ]
        cov_keys = ["seluruh_testing", "didukung_api", "tidak_didukung_api"]
        r2_cov = [coverage_groups[k]["r2"] for k in cov_keys]
        bars = axes[1].bar(cov_labels, r2_cov, color=[navy, teal, rust])
        axes[1].axhline(0.0, color="#102A43", linewidth=0.9)
        axes[1].set_ylim(-0.05, 0.92)
        axes[1].set_ylabel("R²")
        axes[1].set_title("R² per kelompok cakupan")
        axes[1].grid(axis="y", alpha=0.25)
        for bar, value in zip(bars, r2_cov):
            axes[1].text(bar.get_x() + bar.get_width() / 2, value + 0.025, f"{value:.3f}",
                         ha="center", fontsize=9, fontweight="bold")

        x = range(3)
        width = 0.36
        mae_cov = [coverage_groups[k]["mae"] / 1e6 for k in cov_keys]
        rmse_cov = [coverage_groups[k]["rmse"] / 1e6 for k in cov_keys]
        axes[2].bar([i - width / 2 for i in x], mae_cov, width=width, color=teal, label="MAE")
        axes[2].bar([i + width / 2 for i in x], rmse_cov, width=width, color=navy, label="RMSE")
        axes[2].set_xticks(list(x), cov_labels)
        axes[2].set_ylim(0, 82)  # ruang atas agar label RMSE 72,0 tidak menyentuh batas
        axes[2].set_ylabel("Error (juta Rupiah)")
        axes[2].set_title("MAE dan RMSE per kelompok")
        axes[2].grid(axis="y", alpha=0.25)
        axes[2].legend(frameon=False)
        for i, (a, b) in enumerate(zip(mae_cov, rmse_cov)):
            axes[2].text(i - width / 2, a + 1.0, f"{a:,.1f}".replace(",", "."), ha="center", fontsize=8)
            axes[2].text(i + width / 2, b + 1.0, f"{b:,.1f}".replace(",", "."), ha="center", fontsize=8)
        fig.suptitle("Evaluasi Cakupan API: Seluruh Testing vs Subset", fontsize=13, fontweight="bold")
        add_source(fig, "Sumber: verifikasi Tarisha via source_record_hash. Metrik seluruh testing tetap menjadi metrik utama.")
        fig.tight_layout(rect=[0, 0.06, 1, 0.92])
        path = FIG_DIR / "02_evaluasi_cakupan_api.png"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        created.append(path.name)

    # 03 ------------------------------------------------------------------
    brand_rows = [g for g in groups if g["jenis_kelompok"] == "merek" and g["n"] >= MIN_N_FOR_R2]
    if brand_rows:
        fig, ax = plt.subplots(figsize=(10, 4.6))
        labels = [f"{g['nama_kelompok']}\n(n={g['n']})" for g in brand_rows]
        x = range(len(brand_rows))
        width = 0.36
        mae_b = [g["mae_idr"] / 1e6 for g in brand_rows]
        rmse_b = [g["rmse_idr"] / 1e6 for g in brand_rows]
        median_b = [g["median_absolute_error_idr"] / 1e6 for g in brand_rows]
        ax.bar([i - width / 2 for i in x], mae_b, width=width, color=teal, label="MAE")
        ax.bar([i + width / 2 for i in x], rmse_b, width=width, color=navy, label="RMSE")
        ax.scatter(list(x), median_b, color=rust, s=62, zorder=5, marker="D", label="Median |error|")
        ax.set_xticks(list(x), labels, rotation=0, ha="center")
        ax.set_ylabel("Error (juta Rupiah)")
        ax.set_title("MAE, RMSE, dan Median |Error| per Merek pada Testing (hanya n ≥ 5)")
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, ncols=3, loc="upper left")
        for i, (a, b) in enumerate(zip(mae_b, rmse_b)):
            ax.text(i - width / 2, a + 1.0, f"{a:,.1f}".replace(",", "."), ha="center", fontsize=8)
            ax.text(i + width / 2, b + 1.0, f"{b:,.1f}".replace(",", "."), ha="center", fontsize=8)
        add_source(fig, "Sumber: verifikasi Tarisha via pemetaan source_record_hash ke data_bersih.csv. Merek dengan n < 5 tidak ditampilkan.")
        fig.tight_layout(rect=[0, 0.10, 1, 0.96])
        path = FIG_DIR / "03_error_per_merek.png"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        created.append(path.name)

    # 04 ------------------------------------------------------------------
    segment_rows = [g for g in groups if g["jenis_kelompok"] == "segmen_harga"]
    bounds = extra["batas_segmen_harga_tercile"]
    if segment_rows:
        def juta_text(v: float) -> str:
            return f"{v / 1e6:,.0f}".replace(",", ".")

        # Label mengikuti aturan pengelompokan aktual script:
        # bawah <= batas 1/3; tengah > batas 1/3 s.d. <= batas 2/3; atas > batas 2/3.
        seg_labels = [
            f"Tercile bawah\n≤ Rp{juta_text(bounds['batas_kuantil_1_3_idr'])} jt\n(n={segment_rows[0]['n']})",
            f"Tercile tengah\n> Rp{juta_text(bounds['batas_kuantil_1_3_idr'])} jt s.d.\n≤ Rp{juta_text(bounds['batas_kuantil_2_3_idr'])} jt\n(n={segment_rows[1]['n']})",
            f"Tercile atas\n> Rp{juta_text(bounds['batas_kuantil_2_3_idr'])} jt\n(n={segment_rows[2]['n']})",
        ]
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), gridspec_kw={"width_ratios": [1, 1.35]})
        r2_seg = [g["r2"] if g["r2"] is not None else 0 for g in segment_rows]
        bars = axes[0].bar(seg_labels, r2_seg, color=[slate, teal, navy])
        axes[0].axhline(0.0, color="#102A43", linewidth=0.9)
        axes[0].set_ylim(-0.95, 0.24)  # ruang atas agar label R² 0,131 tidak menyentuh batas
        axes[0].set_ylabel("R²")
        axes[0].set_title("R² per segmen harga")
        axes[0].grid(axis="y", alpha=0.25)
        for bar, g in zip(bars, segment_rows):
            axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                         f"{g['r2']:.3f}" if g["r2"] is not None else "-",
                         ha="center", fontsize=9, fontweight="bold")
        x = range(len(segment_rows))
        width = 0.36
        mae_s = [g["mae_idr"] / 1e6 for g in segment_rows]
        rmse_s = [g["rmse_idr"] / 1e6 for g in segment_rows]
        median_s = [g["median_absolute_error_idr"] / 1e6 for g in segment_rows]
        axes[1].bar([i - width / 2 for i in x], mae_s, width=width, color=teal, label="MAE")
        axes[1].bar([i + width / 2 for i in x], rmse_s, width=width, color=navy, label="RMSE")
        axes[1].scatter(list(x), median_s, color=rust, s=62, marker="D", zorder=5, label="Median |error|")
        axes[1].set_xticks(list(x), seg_labels)
        axes[1].set_ylim(0, 72)  # ruang atas agar label RMSE 62,9 tidak menyentuh batas
        axes[1].set_ylabel("Error (juta Rupiah)")
        axes[1].set_title("MAE, RMSE, dan Median |Error|")
        axes[1].grid(axis="y", alpha=0.25)
        axes[1].legend(frameon=False)
        for i, (a, b) in enumerate(zip(mae_s, rmse_s)):
            axes[1].text(i - width / 2, a + 1.0, f"{a:,.1f}".replace(",", "."), ha="center", fontsize=8.5)
            axes[1].text(i + width / 2, b + 1.0, f"{b:,.1f}".replace(",", "."), ha="center", fontsize=8.5)
        fig.suptitle("Error per Segmen Harga Aktual (Tercile Testing, n=122)", fontsize=13, fontweight="bold")
        add_source(fig, "Sumber: verifikasi Tarisha dari pasangan actual–predicted tersimpan. Batas tercile adalah kuantil 1/3 dan 2/3 harga aktual testing.")
        fig.tight_layout(rect=[0, 0.08, 1, 0.92])
        path = FIG_DIR / "04_error_per_segmen_harga.png"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        created.append(path.name)

    # 05 ------------------------------------------------------------------
    sensitivity = extra["sensitivitas_mengeluarkan_error_terbesar"]
    if sensitivity:
        fig, ax = plt.subplots(figsize=(9.5, 4.4))
        ks = [s["jumlah_error_terbesar_dikeluarkan"] for s in sensitivity]
        mae_sens = [s["mae"] / 1e6 for s in sensitivity]
        rmse_sens = [s["rmse"] / 1e6 for s in sensitivity]
        ax.plot(ks, mae_sens, marker="o", color=teal, linewidth=2, label="MAE")
        ax.plot(ks, rmse_sens, marker="s", color=navy, linewidth=2, label="RMSE")
        ax.set_xticks(ks)
        ax.set_xlabel("Jumlah observasi error absolut terbesar yang dikeluarkan (kumulatif)")
        ax.set_ylabel("Error (juta Rupiah)")
        ax.set_title("Sensitivitas MAE/RMSE bila Error Terbesar Dikeluarkan Bertahap")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
        ax.set_ylim(11, 44)
        for k, a, b in zip(ks, mae_sens, rmse_sens):
            ax.text(k, a - 2.2, f"{a:,.1f}".replace(",", "."), ha="center", fontsize=8.5)
            ax.text(k, b + 1.2, f"{b:,.1f}".replace(",", "."), ha="center", fontsize=8.5)
        add_source(fig, "Analisis sensitivitas pada 122 pasangan tersimpan. Titik k=0 adalah metrik utama; grafik ini bukan metrik baru yang dipilih.")
        fig.tight_layout(rect=[0, 0.10, 1, 0.96])
        path = FIG_DIR / "05_sensitivitas_error_ekstrem.png"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        created.append(path.name)

    # 06 ------------------------------------------------------------------
    boot = extra["bootstrap"]
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.4))
    r2_point = float(original["test"]["r2"])
    r2_lo = boot["interval_r2"]["batas_bawah"]
    r2_hi = boot["interval_r2"]["batas_atas"]
    axes[0].errorbar([r2_point], [0], xerr=[[r2_point - r2_lo], [r2_hi - r2_point]],
                     fmt="o", color=navy, ecolor=navy, capsize=5, markersize=7)
    axes[0].set_yticks([0], ["R² testing"])
    axes[0].set_ylim(-0.55, 0.55)
    axes[0].set_xlim(r2_lo - 0.06, r2_hi + 0.06)
    axes[0].set_xlabel("R²")
    axes[0].set_title("Bootstrap 95% (persentil): R²")
    axes[0].grid(axis="x", alpha=0.25)
    axes[0].text(r2_point, 0.34, f"titik {r2_point:.4f}  [{r2_lo:.4f}, {r2_hi:.4f}]",
                 ha="center", fontsize=9)

    labels_e = ["MAE", "RMSE"]
    points_e = [float(original["test"]["mae"]) / 1e6, float(original["test"]["rmse"]) / 1e6]
    lowers_e = [boot["interval_mae_idr"]["batas_bawah"] / 1e6,
                boot["interval_rmse_idr"]["batas_bawah"] / 1e6]
    uppers_e = [boot["interval_mae_idr"]["batas_atas"] / 1e6,
                boot["interval_rmse_idr"]["batas_atas"] / 1e6]
    y_pos = [1, 0]
    axes[1].set_xlim(min(lowers_e) - 3.0, max(uppers_e) + 3.0)
    axes[1].set_ylim(-0.55, 1.55)
    for y, lab, pt, lo, hi in zip(y_pos, labels_e, points_e, lowers_e, uppers_e):
        axes[1].errorbar([pt], [y], xerr=[[pt - lo], [hi - pt]], fmt="o",
                         color=teal if lab == "MAE" else navy,
                         ecolor=teal if lab == "MAE" else navy, capsize=5, markersize=7)
        # Anotasi diletakkan di dalam panel (di bawah garis interval) agar
        # tidak terpotong dan tidak bertabrakan dengan judul panel.
        axes[1].text(pt, y - 0.32, f"{pt:,.2f}".replace(",", ".") +
                     f"  [{lo:,.2f}, {hi:,.2f}]", va="center", ha="center", fontsize=9)
    axes[1].set_yticks(y_pos, labels_e)
    axes[1].set_xlabel("Error (juta Rupiah)")
    axes[1].set_title("Bootstrap 95% (persentil): MAE dan RMSE")
    axes[1].grid(axis="x", alpha=0.25)
    fig.suptitle("Interval Kepercayaan Bootstrap Kondisional (B=2.000, seed=42)",
                 fontsize=13, fontweight="bold")
    add_source(fig, "Interval kondisional terhadap model dan sampel testing yang ada; bukan prediction interval harga individual.")
    fig.subplots_adjust(left=0.09, right=0.985, top=0.88, bottom=0.10, hspace=0.65)
    path = FIG_DIR / "06_bootstrap_confidence_interval.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    created.append(path.name)

    return created


# --------------------------------------------------------------------------
# Penulisan keluaran JSON/Markdown/CSV
# --------------------------------------------------------------------------
def write_markdown_summary(result: dict, chart_files: list[str]) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    original = result["hasil_evaluasi_asli_proyek"]
    recomputed = result["verifikasi_ulang"]["metrik_testing_hitung_ulang"]
    extra = result["analisis_tambahan_tarisha"]
    gen = extra["generalisasi"]
    coverage_groups = extra.get("cakupan_api_per_kelompok", {})
    boot = extra["bootstrap"]
    checks = result["verifikasi_ulang"]["pemeriksaan"]

    lines: list[str] = []
    lines.append("# Ringkasan Verifikasi Metrik Tersimpan — AutoValue")
    lines.append("")
    lines.append("**Penanggung jawab:** Tarisha Ramadhanty (NIM 2023520053), Machine Learning Evaluation Analyst  ")
    lines.append("**Sifat dokumen:** hasil yang dibuat otomatis oleh `evaluation/verifikasi_metrik_tersimpan.py`. ")
    lines.append("Angka pada bagian *hasil evaluasi asli* disalin apa adanya dari artefak proyek; "
                 "angka pada bagian *verifikasi ulang* dan *analisis tambahan* adalah hasil script ini.")
    lines.append("")
    lines.append("## Sumber data yang dibaca (read-only)")
    lines.append("")
    lines.append("| Sumber | SHA-256 saat script dijalankan |")
    lines.append("|---|---|")
    lines.append(f"| `model/evaluation_metrics.json` | `{result['sumber_data']['evaluation_metrics']['sha256']}` |")
    lines.append(f"| `model/model_metadata.json` | `{result['sumber_data']['model_metadata']['sha256']}` |")
    lines.append(f"| `dataset/processed/data_bersih.csv` | `{result['sumber_data']['data_bersih']['sha256']}` |")
    lines.append("")
    lines.append("- Metode: perhitungan pustaka standar; residual = aktual − prediksi; "
                 "toleransi R² absolut/relatif 10⁻⁹, MAE/RMSE absolut Rp0,0001 dan relatif 10⁻⁹; "
                 "kuantil interpolasi linear; std CV populasi (ddof=0).")
    lines.append(f"- Status verifikasi keseluruhan: **{result['verifikasi_ulang']['status_keseluruhan']}** "
                 f"({result['verifikasi_ulang']['jumlah_pass']} PASS, {result['verifikasi_ulang']['jumlah_fail']} FAIL).")
    lines.append("")

    lines.append("## 1. Hasil evaluasi asli proyek (kutipan artefak, bukan hitung ulang)")
    lines.append("")
    lines.append("| Evaluasi asli | R² | MAE (Rp) | RMSE (Rp) |")
    lines.append("|---|---:|---:|---:|")
    for label, key in (("Training", "train"), ("Testing", "test"), ("Baseline mean", "baseline")):
        m = original[key]
        lines.append(f"| {label} | {m['r2']:.6f} | {format_idr(m['mae'])} | {format_idr(m['rmse'])} |")
    lines.append("")
    lines.append(f"- Metrik testing asli yang dikutip: R² {original['test']['r2']:.6f}, "
                 f"MAE Rp{format_idr(original['test']['mae'])}, RMSE Rp{format_idr(original['test']['rmse'])}.")
    lines.append("- Varasi antar-fold CV dan nilai design-matrix/koefisien dikutip di JSON; "
                 "tidak dihitung ulang oleh script ini (lihat keterbatasan pada JSON).")
    lines.append("")
    lines.append("## 2. Hasil verifikasi ulang oleh script ini")
    lines.append("")
    lines.append(f"- n pasangan testing: {recomputed['n']} (ekspektasi snapshot audit: 122).")
    lines.append(f"- R² hitung ulang: {recomputed['r2']:.10f}; MAE: Rp{format_idr(recomputed['mae'])}; "
                 f"RMSE: Rp{format_idr(recomputed['rmse'])}.")
    lines.append("")
    lines.append("| Pemeriksaan | Status |")
    lines.append("|---|---|")
    for c in checks:
        lines.append(f"| {c['pemeriksaan']} | {c['status']} |")
    lines.append("")
    lines.append("## 3. Analisis tambahan Tarisha — generalisasi")
    lines.append("")
    lines.append(f"- Selisih R² training − testing: {gen['selisih_r2_training_minus_testing']:.6f}.")
    lines.append(f"- Kenaikan MAE testing terhadap training: {gen['persentase_kenaikan_mae_testing_terhadap_training']:.2f}%.")
    lines.append(f"- Kenaikan RMSE testing terhadap training: {gen['persentase_kenaikan_rmse_testing_terhadap_training']:.2f}%.")
    lines.append(f"- Penurunan MAE testing terhadap baseline: {gen['persentase_penurunan_mae_testing_terhadap_baseline']:.2f}%.")
    lines.append(f"- Penurunan RMSE testing terhadap baseline: {gen['persentase_penurunan_rmse_testing_terhadap_baseline']:.2f}%.")
    lines.append(f"- {gen['catatan']}")
    lines.append("")
    cv = extra["variasi_cross_validation"]
    lines.append("| Konfigurasi CV | Mean R² | Rentang R² fold | Mean RMSE (Rp) | Std RMSE (Rp) |")
    lines.append("|---|---:|---|---:|---:|")
    for name, data in cv.items():
        lines.append(
            f"| {name} | {data['mean_r2']:.6f} | {data['r2_fold_min']:.4f}–{data['r2_fold_max']:.4f} "
            f"| {format_idr(data['mean_rmse'])} | {format_idr(data['std_rmse'])} |")
    lines.append("")

    if coverage_groups:
        lines.append("## 4. Analisis tambahan Tarisha — cakupan API (pemetaan hash terverifikasi)")
        lines.append("")
        lines.append(f"- Metode pemetaan: {extra['pemetaan_dan_cakupan_api']['metode_pemetaan']}")
        lines.append("")
        lines.append("| Kelompok | n | R² | MAE (Rp) | RMSE (Rp) |")
        lines.append("|---|---:|---:|---:|---:|")
        for label, key in (("Seluruh testing", "seluruh_testing"),
                           ("Didukung API", "didukung_api"),
                           ("Tidak didukung API", "tidak_didukung_api")):
            g = coverage_groups[key]
            lines.append(
                f"| {label} | {g['n']} | {g['r2']:.6f} | {format_idr(g['mae'])} | {format_idr(g['rmse'])} |")
        lines.append("")
        lines.append("- Metrik seluruh testing adalah metrik utama. Subset didukung API tidak menggantikannya.")
        lines.append("")
    else:
        lines.append("## 4. Analisis cakupan API — belum dapat dilakukan")
        lines.append("")
        lines.append("- Pemetaan `source_record_hash` tidak terverifikasi penuh; detail ketidakcocokan ada pada JSON.")
        lines.append("")

    lines.append("## 5. Analisis tambahan Tarisha — error ekstrem dan sensitivitas")
    lines.append("")
    lines.append(f"- Kontribusi 5 absolute error terbesar terhadap total squared error testing: "
                 f"{extra['error_ekstrem']['kontribusi_sse_5_terbesar_persen']:.2f}%.")
    lines.append("- Rincian identitas dan kontribusi per observasi ada pada `tabel_error_ekstrem.csv`.")
    lines.append("")
    lines.append("| Error terbesar dikeluarkan (kumulatif) | n tersisa | MAE (Rp) | RMSE (Rp) |")
    lines.append("|---:|---:|---:|---:|")
    for s in extra["sensitivitas_mengeluarkan_error_terbesar"]:
        lines.append(f"| {s['jumlah_error_terbesar_dikeluarkan']} | {s['n_tersisa']} | "
                     f"{format_idr(s['mae'])} | {format_idr(s['rmse'])} |")
    lines.append("")
    lines.append("## 6. Analisis tambahan Tarisha — ketidakpastian metrik (bootstrap kondisional)")
    lines.append("")
    lines.append(f"- Metode: {boot['metode']}, B={boot['jumlah_iterasi']}, seed={boot['random_seed']}, "
                 f"tingkat kepercayaan {int(boot['confidence_level']*100)}%.")
    lines.append(f"- Unit resampling: {boot['unit_resampling']} (jumlah kelompok: {boot['jumlah_kelompok']}; "
                 f"semua kelompok tunggal: {boot['semua_kelompok_tunggal']}).")
    lines.append(f"- {boot['catatan_kelompok_tunggal']}")
    lines.append(f"- Replikasi R² tidak valid: {boot['replikasi_r2_tidak_valid']}; {boot['penanganan_r2_tidak_valid']}")
    lines.append("")
    lines.append("| Metrik | Titik estimasi testing (artefak) | Interval bootstrap 95% |")
    lines.append("|---|---:|---|")
    lines.append(f"| R² | {original['test']['r2']:.6f} | [{boot['interval_r2']['batas_bawah']:.6f}, {boot['interval_r2']['batas_atas']:.6f}] |")
    lines.append(f"| MAE (Rp) | {format_idr(original['test']['mae'])} | [Rp{format_idr(boot['interval_mae_idr']['batas_bawah'])}, Rp{format_idr(boot['interval_mae_idr']['batas_atas'])}] |")
    lines.append(f"| RMSE (Rp) | {format_idr(original['test']['rmse'])} | [Rp{format_idr(boot['interval_rmse_idr']['batas_bawah'])}, Rp{format_idr(boot['interval_rmse_idr']['batas_atas'])}] |")
    lines.append("")
    lines.append(f"- Interpretasi: {boot['interpretasi']}")
    lines.append("")
    lines.append("## 7. Analisis yang belum dapat dilakukan / di luar script ini")
    lines.append("")
    for item in result["belum_dapat_dilakukan_atau_tidak_dikerjakan_script_ini"]:
        lines.append(f"- {item}")
    lines.append("")
    lines.append("## 8. Visualisasi yang dihasilkan script ini")
    lines.append("")
    if chart_files:
        for name in chart_files:
            lines.append(f"- `evaluation/visualisasi/{name}`")
    else:
        lines.append("- Tidak ada grafik: Matplotlib tidak tersedia pada lingkungan ini. "
                     "Perhitungan numerik tetap berhasil; pemasangan dependensi tidak dilakukan tanpa persetujuan.")
    lines.append("")
    lines.append("## Keterbatasan umum")
    lines.append("")
    lines.append("- Script ini memverifikasi aritmetika dari pasangan actual–predicted yang *tersimpan*; "
                 "script ini tidak membuktikan ulang proses pelatihan dan tidak memakai PKL.")
    lines.append("- Bootstrap di sini bersifat kondisional (model tetap, sampel tetap).")
    lines.append("- Kelompok dengan n < 5 ditandai bukti terbatas pada `tabel_error_per_grup.csv` dan tidak diberi peringkat.")
    lines.append("")

    out_path = OUT_DIR / "ringkasan_verifikasi.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def write_csv_outputs(result: dict) -> tuple[Path, Path]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    group_path = OUT_DIR / "tabel_error_per_grup.csv"
    with group_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "jenis_kelompok", "nama_kelompok", "n", "r2", "mae_idr", "rmse_idr",
            "median_absolute_error_idr", "mean_residual_idr", "status_bukti", "catatan"])
        writer.writeheader()
        for row in result["error_per_grup"]:
            writer.writerow(row)

    extreme_path = OUT_DIR / "tabel_error_ekstrem.csv"
    with extreme_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "kategori", "peringkat", "source_record_hash", "brand", "model",
            "production_year", "mileage", "transmission", "location", "status_api",
            "segmen_harga", "harga_aktual_idr", "harga_prediksi_idr", "residual_idr",
            "absolute_error_idr", "kontribusi_sse_persen"])
        writer.writeheader()
        for row in result["analisis_tambahan_tarisha"]["error_ekstrem"]["daftar"]:
            writer.writerow(row)
    return group_path, extreme_path


def main() -> int:
    result = run_analysis()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    chart_files = make_charts(result)

    # Catatkan status grafik ke dalam JSON sebelum ditulis.
    result["visualisasi"] = {
        "folder": "evaluation/visualisasi/",
        "file": chart_files,
        "matplotlib_tersedia": bool(chart_files),
        "catatan": (
            "Grafik dibuat dari angka hasil analisis script ini pada 300 DPI."
            if chart_files else
            "Matplotlib tidak tersedia; tidak ada grafik yang dibuat dan tidak ada dependensi yang dipasang."
        ),
    }

    json_path = OUT_DIR / "ringkasan_verifikasi.json"
    json_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    md_path = write_markdown_summary(result, chart_files)
    group_csv, extreme_csv = write_csv_outputs(result)

    checks = result["verifikasi_ulang"]
    print(f"Verifikasi metrik: {checks['jumlah_pass']} PASS, {checks['jumlah_fail']} FAIL "
          f"(status {checks['status_keseluruhan']})")
    cov = result["analisis_tambahan_tarisha"].get("cakupan_api_per_kelompok", {})
    if cov:
        print(f"Cakupan API: seluruh={cov['seluruh_testing']['n']}, "
              f"didukung={cov['didukung_api']['n']}, "
              f"tidak didukung={cov['tidak_didukung_api']['n']}")
    else:
        print("Cakupan API: pemetaan hash tidak terverifikasi; lihat ringkasan_verifikasi.json")
    print(f"Bootstrap: B={result['analisis_tambahan_tarisha']['bootstrap']['jumlah_iterasi']}, "
          f"seed={result['analisis_tambahan_tarisha']['bootstrap']['random_seed']}")
    print(f"Grafik dibuat: {len(chart_files)} file")
    print(f"Output JSON : {json_path.relative_to(ROOT)}")
    print(f"Output MD   : {md_path.relative_to(ROOT)}")
    print(f"Output CSV  : {group_csv.relative_to(ROOT)}")
    print(f"Output CSV  : {extreme_csv.relative_to(ROOT)}")
    return 0 if checks["jumlah_fail"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
