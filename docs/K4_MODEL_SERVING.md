# K4 — Model Serving and Deployment

## 1. Informasi Komponen

- Project: AI4I Predictive Maintenance
- Kelompok: 9
- Penanggung jawab: Feby Angelina (123450039)
- Komponen: K4 — Model Serving and Deployment
- Framework: FastAPI
- Model Registry: MLflow
- Containerization: Docker
- Python: 3.11

## 2. Tujuan

Komponen K4 menyediakan layanan REST API untuk melakukan
prediksi kegagalan mesin menggunakan model champion yang
tersedia pada MLflow Model Registry.

API juga menyediakan validasi input, pemeriksaan status
layanan, penanganan ketidaktersediaan model, dan pencatatan
aktivitas prediksi untuk kebutuhan monitoring K6.

## 3. Struktur Implementasi

- api/main.py: endpoint dan lifecycle aplikasi.
- api/schemas.py: validasi input dan output.
- api/model_loader.py: pemuatan model champion.
- api/prediction_logger.py: pencatatan prediksi.
- tests/test_api.py: unit testing API.
- Dockerfile: konfigurasi container.
- .dockerignore: pengecualian file dari build context.

## 4. Integrasi Model Registry

Registered model:
machine_failure_prediction

Model alias:
champion

Model URI:
models:/machine_failure_prediction@champion

Model loader mencari versi model berdasarkan alias champion,
kemudian memuat versi tersebut secara spesifik.

Model dimuat saat aplikasi dijalankan. Restart aplikasi
diperlukan untuk memuat champion terbaru.

Model harus mendukung predict dan predict_proba serta
menerima enam fitur mentah sesuai skema preprocessing.

## 5. Menjalankan API Secara Lokal

Pastikan Python 3.11 dan dependency telah tersedia.

```bash
python -m pip install -r requirements.txt
```

Apabila menggunakan MLflow Tracking Server bersama,
atur environment variable MLFLOW_TRACKING_URI sesuai
alamat server yang diberikan penanggung jawab K3.

Jalankan aplikasi:

```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Swagger UI:

http://127.0.0.1:8000/docs

## 6. API Endpoints

### GET /health

Memeriksa status aplikasi dan ketersediaan model.

HTTP 200 menunjukkan aplikasi dapat merespons request.
Status degraded menunjukkan model belum tersedia.

Respons aktual saat NO_CHAMPION:

```json
{
  "status": "degraded",
  "model_loaded": false,
  "model_version": null
}
```

### POST /predict

Menerima enam fitur mesin untuk melakukan prediksi.

Contoh request:

```json
{
  "type": "M",
  "air_temperature_k": 298.1,
  "process_temperature_k": 308.6,
  "rotational_speed_rpm": 1551,
  "torque_nm": 42.8,
  "tool_wear_min": 100
}
```

Output ketika model tersedia:

- prediction: kelas prediksi 0 atau 1.
- failure_probability: probabilitas kegagalan mesin.
- model_version: versi model yang digunakan.

Status HTTP:

- 200: prediksi berhasil.
- 422: input tidak valid.
- 503: model champion tidak tersedia.
- 500: terjadi kesalahan internal.

## 7. Validasi Input

| Fitur | Ketentuan |
|---|---|
| type | L, M, H |
| air_temperature_k | 250–350 |
| process_temperature_k | 250–400 |
| rotational_speed_rpm | 0–10000 |
| torque_nm | 0–200 |
| tool_wear_min | 0–500 |

Input tambahan di luar skema tidak diperbolehkan.

## 8. Prediction Logging

Lokasi default:

logs/predictions.jsonl

Log mencatat:

- Identitas prediksi.
- Timestamp dalam UTC.
- Fitur input.
- Hasil prediksi.
- Probabilitas kegagalan.
- Versi model.
- Latency dalam milidetik.
- Actual label, dengan nilai awal null.

Lokasi log dapat dikonfigurasi menggunakan environment
variable PREDICTION_LOG_PATH.

Actual label harus berasal dari observasi aktual dan
tidak boleh disamakan dengan hasil prediksi.

Format log perlu dikoordinasikan dengan komponen K6
untuk monitoring data drift dan performa model.

## 9. Docker Deployment

Build image:

```bash
docker build -t mlops-kel09-api:local .
```

Menjalankan container dengan MLflow server yang dapat
diakses dari container:

```bash
docker run --rm -p 8000:8000 \
  -e MLFLOW_TRACKING_URI="$MLFLOW_TRACKING_URI" \
  -v "$(pwd)/logs:/app/logs" \
  mlops-kel09-api:local
```

MLFLOW_TRACKING_URI harus diatur sebelum menjalankan
container. Akses model registry dan artefak model juga
harus tersedia dari dalam container.

Docker healthcheck menggunakan endpoint /health.
Healthcheck memeriksa ketersediaan aplikasi, bukan
menjamin model champion tersedia.

## 10. Hasil Pengujian

Tanggal pengujian: 14 Desember 2026.

| Pengujian | Hasil | Status |
|---|---|---|
| Unit testing API | 9 passed | PASS |
| Repository testing | 53 passed, 1 skipped | PASS |
| Ruff | All checks passed | PASS |
| FastAPI startup | Berhasil | PASS |
| Swagger UI | Berhasil ditampilkan | PASS |
| GET /health | HTTP 200 | PASS |
| POST /predict tanpa champion | HTTP 503 | PASS |
| POST /predict input tidak valid | HTTP 422 | PASS |
| GitHub Actions Docker Build Check | Success | PASS |
| Prediksi menggunakan champion aktual | Belum diuji | PENDING |
| Runtime Docker container | Belum diuji | PENDING |

Satu pengujian repository dilewati karena artefak
dataset DVC belum tersedia pada environment lokal.

Pengujian repository menghasilkan 14 warnings yang
tidak menyebabkan kegagalan pengujian.

## 11. Kompatibilitas Dependency

Ditemukan ketidakcocokan antara Pandas 3.x dan Evidently
yang menyebabkan kegagalan test collection.

Perbaikan pada requirements.txt:

pandas>=2.2.0,<3.0

Validasi lokal menggunakan Pandas 2.3.3 menghasilkan
53 passed dan 1 skipped.

Perbaikan ini juga memungkinkan CI/CD melanjutkan
pengujian hingga Docker Build Check berhasil.

## 12. Status dan Dependensi Integrasi

Implementasi dan pengujian independen K4 telah selesai.

Integrasi prediksi aktual belum dapat dilakukan karena
laporan model registration masih berstatus NO_CHAMPION.

Kebutuhan integrasi K3:

- Model memenuhi seluruh kriteria promosi.
- Model terdaftar pada MLflow Model Registry.
- Model memiliki alias champion.
- Tracking server dan artefak model dapat diakses.

Kebutuhan integrasi K6:

- Kesepakatan format prediction log.
- Ketersediaan reference data.
- Ketersediaan actual label untuk evaluasi performa.

Docker image berhasil dibangun melalui GitHub Actions.
Pengujian runtime container masih belum dilakukan.

## 13. Pull Request

PR #8:
https://github.com/ZailaniSatria/MLOPS_Kelompok_9/pull/8

Branch:
feat/api-deployment

## 14. Integrasi K4–K6

Adapter integrasi tersedia pada:

api/monitoring_adapter.py

Adapter menghubungkan prediction log K4 dengan
fungsi monitoring K6 tanpa mengubah modul K6.

### Fungsi Adapter

- load_prediction_logs():
  Membaca file JSONL dan memetakan nama fitur
  API ke nama kolom asli AI4I 2020.

- prepare_drift_data():
  Mengambil enam fitur mentah untuk perhitungan PSI.

- prepare_performance_data():
  Mengambil label aktual, prediksi, dan probabilitas
  dari observasi yang memiliki label aktual.

### Contoh Penggunaan

```python
from api.monitoring_adapter import (
    load_prediction_logs,
    prepare_drift_data,
    prepare_performance_data,
)

from src.monitoring.drift_report import feature_psi
from src.monitoring.performance import evaluate_performance

logs = load_prediction_logs()

if not logs.empty:
    current = prepare_drift_data(logs)

    # Reference merupakan data referensi model.
    # PSI dapat dihitung setelah reference tersedia.
    # psi = feature_psi(reference, current)

    y_true, y_pred, probabilities = (
        prepare_performance_data(logs)
    )

    metrics = evaluate_performance(
        y_true,
        y_pred,
        probabilities,
        min_failures=1,
    )
```

Nilai min_failures pada contoh hanya untuk ilustrasi.
Batas minimum aktual harus disepakati dengan K6.

Monitoring performa harus menggunakan data dari
versi model dan periode monitoring yang sesuai.

### Hasil Pengujian Integrasi

- Unit dan integration testing adapter: 7 passed.
- Repository testing: 60 passed, 1 skipped.
- Ruff: All checks passed.
- Failed tests: 0.

Pengujian integrasi menggunakan fixture terkontrol,
bukan hasil prediksi model champion aktual.

Kompatibilitas adapter dengan fungsi feature_psi()
dan evaluate_performance() telah teruji.

Monitoring aktual masih membutuhkan model champion,
prediction log, reference data, dan label aktual.

Adapter belum menjalankan monitoring atau retraining
secara otomatis.
