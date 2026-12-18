# K6–K7: Monitoring dan Automated Retraining

## 1. Identitas Proyek

- Proyek: Implementasi End-to-End MLOps Pipeline untuk Prediksi Kegagalan Mesin Industri
- Dataset: AI4I 2020 Predictive Maintenance
- Kelompok: 9
- Penanggung jawab: Rosalia Siregar
- NIM: 123450036
- Komponen: K6 (Monitoring) dan K7 (Re-development/Retraining)

## 2. Tujuan Implementasi

Komponen K6 bertujuan memantau perubahan distribusi data dan performa model setelah model digunakan. Monitoring dilakukan terhadap batch data baru maupun prediction log yang dihasilkan oleh layanan prediksi K4.

Komponen K7 bertujuan menjalankan pelatihan ulang model berdasarkan hasil monitoring, mengevaluasi challenger terhadap champion, serta menyediakan mekanisme registrasi dan promosi model melalui MLflow Model Registry.

Pelatihan ulang dan promosi tidak dilakukan secara langsung setiap kali terdapat data baru. Proses tersebut mempertimbangkan ambang monitoring, ketersediaan champion, konfigurasi pelatihan, hasil evaluasi, dan persyaratan pengujian.

## 3. Arsitektur Integrasi

```mermaid
flowchart TD
    K1[K1 - Data Management] --> B[Batch Data Baru]
    K4[K4 - Model Serving] --> L[Prediction Log]

    B --> K6[K6 - Monitoring]
    L --> K6

    K6 --> D[Data Drift Monitoring]
    K6 --> P[Performance Monitoring]

    D --> T{Retraining Trigger}
    P --> T

    T -->|Tidak| N[NO_RETRAIN]
    T -->|Ya| S{Sumber Data Sesuai}

    S -->|Tidak| U[UNSUPPORTED_SOURCE]
    S -->|Ya| K7[K7 - Retraining]

    K3[K3 - Model Registry] --> K7
    K2[K2 - Training Configuration] --> K7

    K7 --> C[Training Challenger]
    C --> E[Evaluasi Champion dan Challenger]
    E --> G{Promotion Gate}

    K5[K5 - CI/CD dan Testing] --> G

    G -->|Tidak Lulus| R[RETAIN]
    G -->|Lulus| A{Promosi Diizinkan}

    A -->|Tidak| F[PROMOTION_DISABLED]
    A -->|Ya| M[Registrasi Challenger]

    M --> V[Pemeriksaan Versi Champion]
    V --> H[Pembaruan Alias Champion]
    H --> K3
```

Integrasi K7 menggunakan batch data berlabel sebagai sumber retraining. Prediction log digunakan untuk monitoring, tetapi keputusan dari prediction log tidak langsung digunakan untuk melatih ulang model pada batch CSV yang berbeda.

## 4. Struktur Implementasi

### 4.1 Komponen K6

| File | Deskripsi |
|---|---|
| src/monitoring/drift_report.py | Perhitungan Population Stability Index (PSI) |
| src/monitoring/evidently_report.py | Pembuatan laporan data drift menggunakan Evidently |
| src/monitoring/performance.py | Evaluasi Recall, F1-score, dan PR-AUC |
| src/monitoring/trigger.py | Penentuan keputusan retraining |
| src/monitoring/run_monitoring.py | Orkestrasi monitoring batch data |
| src/monitoring/prediction_monitoring.py | Monitoring prediction log berdasarkan versi model dan periode |
| api/monitoring_adapter.py | Adapter prediction log dari K4 yang digunakan oleh K6 |

### 4.2 Komponen K7

| File | Deskripsi |
|---|---|
| src/models/retrain.py | Pembagian data adaptasi dan evaluasi serta persiapan data retraining |
| src/models/promotion.py | Evaluasi kelayakan promosi model |
| src/models/registry_adapter.py | Pemuatan champion berdasarkan alias dan versi MLflow |
| src/models/registry_promotion.py | Logging, registrasi, dan pembaruan alias champion |
| src/models/run_retraining.py | Orkestrasi automated retraining |

## 5. Implementasi Monitoring K6

### 5.1 Data Drift Monitoring

Data drift diukur menggunakan Population Stability Index (PSI) dengan membandingkan distribusi data referensi dan data baru.

Fitur yang dipantau meliputi:

1. Type
2. Air temperature [K]
3. Process temperature [K]
4. Rotational speed [rpm]
5. Torque [Nm]
6. Tool wear [min]

Untuk fitur numerik, interval distribusi dibentuk berdasarkan data referensi. Untuk fitur kategorikal, perbandingan dilakukan berdasarkan distribusi kategori.

Implementasi juga menangani nilai yang hilang, kategori baru, dan distribusi referensi yang konstan.

Selain PSI, Evidently digunakan untuk menghasilkan laporan data drift dalam format HTML.

### 5.2 Performance Monitoring

Evaluasi performa menggunakan tiga metrik:

- Recall: kemampuan model mendeteksi kasus kegagalan mesin.
- F1-score: keseimbangan antara precision dan recall.
- PR-AUC: kualitas prediksi kelas positif, dihitung menggunakan average precision.

Evaluasi performa hanya dilakukan apabila label aktual tersedia dan jumlah kasus kegagalan memenuhi batas minimum yang ditentukan.

Apabila label aktual belum tersedia atau representasi kelas tidak mencukupi, metrik performa dinyatakan tidak tersedia.

### 5.3 Retraining Trigger

Konfigurasi monitoring mengikuti params.yaml:

```yaml
monitoring:
  psi_threshold: 0.20
  recall_drop_threshold: 0.05
```

Retraining terpicu apabila:

- Minimal satu fitur memiliki PSI lebih besar dari 0.20; atau
- Penurunan Recall terhadap baseline yang valid lebih besar dari 0.05.

Nilai yang tepat sama dengan ambang tidak memicu retraining.

Apabila baseline Recall atau performa terkini belum tersedia, keputusan trigger hanya mempertimbangkan PSI.

### 5.4 Prediction Log Monitoring

Prediction log diperoleh dari K4 melalui file JSON Lines.

Monitoring dilakukan berdasarkan:

- Versi model yang menghasilkan prediksi.
- Rentang waktu monitoring.
- Enam fitur mentah untuk analisis data drift.
- Prediksi dan probabilitas kegagalan mesin.
- Label aktual apabila tersedia.

Timestamp dikonversi ke UTC agar periode monitoring konsisten.

Prediction log yang belum tersedia ditangani melalui status NO_PREDICTION_DATA.

## 6. Implementasi Automated Retraining K7

### 6.1 Pemuatan Champion

Champion dimuat melalui MLflow Model Registry menggunakan nama model:

```text
machine_failure_prediction
```

Model dimuat berdasarkan versi yang ditunjuk oleh alias:

```text
champion
```

Pemuatan berdasarkan versi spesifik digunakan untuk menjaga identitas model yang dievaluasi selama proses retraining.

Apabila champion belum tersedia, sistem menghasilkan status NO_CHAMPION.

### 6.2 Persiapan Data Retraining

Batch data baru dibagi menjadi dua bagian:

- Adaptation data: 70%.
- Evaluation data: 30%.

Pembagian dilakukan menggunakan stratified split dan random state yang konsisten.

Adaptation data digabungkan dengan data training awal untuk melatih challenger.

Evaluation data tidak digunakan untuk training. Data tersebut digunakan untuk membandingkan performa champion dan challenger secara konsisten.

Dataset test awal tidak digunakan dalam proses retraining ini.

### 6.3 Training Challenger

Challenger dilatih menggunakan pipeline preprocessing dan estimator yang tersedia pada komponen K2.

Konfigurasi algoritma dan hyperparameter diperoleh dari metadata champion dan laporan evaluasi model.

Sistem menangani kondisi ketika konfigurasi training belum tersedia melalui status CONFIG_UNAVAILABLE.

Kesesuaian run ID pada konfigurasi dan metadata champion diperiksa sebelum promosi diizinkan.

### 6.4 Promotion Gate

Kelayakan promosi mengikuti konfigurasi berikut:

```yaml
promotion:
  min_recall: 0.80
  min_f1: 0.70
  min_pr_auc: 0.60
```

Challenger dinyatakan memenuhi kriteria promosi apabila:

1. Recall minimal 0.80.
2. F1-score minimal 0.70.
3. PR-AUC minimal 0.60.
4. Recall challenger lebih tinggi daripada Recall champion.
5. Pengujian pipeline dinyatakan lulus.

Kelayakan promosi tidak secara otomatis mengubah alias champion.

Promosi aktual juga membutuhkan izin eksplisit dan konfigurasi yang telah diverifikasi pada alur integrasi registry.

### 6.5 MLflow Logging dan Model Registration

Hasil retraining dapat disimpan melalui MLflow dengan informasi:

- Algoritma dan hyperparameter.
- Versi serta run ID champion sebelumnya.
- Metrik champion dan challenger.
- Status kelayakan promosi.
- Artefak model challenger.

Jika promosi diizinkan dan seluruh persyaratan terpenuhi, challenger didaftarkan sebagai versi model baru.

Sebelum alias champion diperbarui, sistem memeriksa kembali versi champion untuk mengurangi risiko promosi berdasarkan model pembanding yang sudah berubah.

Pemeriksaan versi ini belum merupakan mekanisme penguncian transaksi untuk promosi bersamaan.

## 7. Cara Menjalankan Pipeline

### 7.1 Persiapan Environment

Instal dependency:

```bash
python -m pip install -r requirements.txt
```

Periksa dependency:

```bash
python -m pip check
```

Environment pengembangan yang digunakan pada validasi lokal:

- Python 3.12.6
- MLflow 3.18.1
- Evidently 0.7.23

GitHub Actions menggunakan Python 3.11 pada Ubuntu.

### 7.2 Persiapan Dataset

Jalankan pipeline pengelolaan data K1:

```bash
python -m src.data.load_data
dvc repro
```

File yang dibutuhkan oleh monitoring batch:

```text
data/processed/train.csv
data/processed/new_batch.csv
```

### 7.3 Menjalankan Batch Monitoring

```bash
python -m src.monitoring.run_monitoring
```

Output:

```text
reports/drift_report.html
reports/monitoring_results.json
```

### 7.4 Menjalankan Prediction Monitoring

Contoh:

```bash
python -m src.monitoring.prediction_monitoring --model-version 1 --start-time 2026-12-15T00:00:00+07:00 --end-time 2026-12-16T00:00:00+07:00
```

Versi model pada contoh merupakan parameter pengujian dan bukan informasi mengenai versi champion produksi.

Parameter tambahan dapat diperiksa melalui:

```bash
python -m src.monitoring.prediction_monitoring --help
```

Output:

```text
reports/prediction_monitoring_results.json
reports/prediction_drift_report.html
```

Laporan HTML prediction monitoring hanya tersedia apabila terdapat prediction log yang sesuai dengan periode dan versi model.

### 7.5 Menjalankan Automated Retraining

```bash
python -m src.models.run_retraining
```

Output:

```text
reports/retraining_results.json
```

CLI menggunakan hasil batch monitoring sebagai sumber keputusan retraining.

Promosi produksi dinonaktifkan secara default. CLI juga belum menerima bukti kelulusan CI secara otomatis sebagai izin promosi.

## 8. Hasil Monitoring Dataset Aktual

Validasi dilakukan menggunakan 5999 observasi data referensi dan 2000 observasi batch data baru.

| Fitur | PSI |
|---|---:|
| Type | 0.004518 |
| Air temperature [K] | 0.006191 |
| Process temperature [K] | 0.012663 |
| Rotational speed [rpm] | 0.037587 |
| Torque [Nm] | 0.031300 |
| Tool wear [min] | 0.172325 |

Seluruh nilai PSI berada di bawah ambang 0.20.

Tool wear memiliki nilai PSI tertinggi, tetapi belum melampaui ambang retraining.

Hasil keputusan monitoring:

```json
{
    "trigger": false,
    "reasons": [],
    "reference": "train.csv",
    "recall_drop": null,
    "performance_available": false
}
```

Status monitoring:

```text
PARTIAL_MONITORING
```

Monitoring masih bersifat parsial karena baseline dan evaluasi penurunan Recall belum tersedia pada eksekusi aktual.

Hasil prediction monitoring aktual:

```text
NO_PREDICTION_DATA
```

Prediction log belum tersedia sehingga evaluasi performa dari layanan prediksi belum dapat dilakukan.

Hasil automated retraining:

```json
{
    "status": "NO_RETRAIN",
    "trigger": false,
    "promote": false,
    "reason": "Ambang retraining tidak terlampaui."
}
```

Tidak terdapat pelatihan ulang atau perubahan champion pada eksekusi dataset aktual tersebut.

## 9. Status Sistem

| Status | Deskripsi |
|---|---|
| PARTIAL_MONITORING | Monitoring belum memiliki informasi lengkap untuk membandingkan performa |
| COMPLETE_MONITORING | Data drift dan perbandingan Recall tersedia |
| NO_PREDICTION_DATA | Prediction log tidak tersedia pada periode yang dipilih |
| NO_RETRAIN | Ambang retraining tidak terlampaui |
| NO_CHAMPION | Champion belum tersedia |
| CONFIG_UNAVAILABLE | Konfigurasi training belum tersedia |
| UNSUPPORTED_SOURCE | Sumber monitoring tidak sesuai dengan batch retraining |
| RETAIN | Challenger tidak memenuhi seluruh persyaratan promosi |
| PROMOTE | Challenger memenuhi kriteria kelayakan promosi |
| PROMOTION_DISABLED | Challenger memenuhi kriteria tetapi promosi tidak diizinkan |
| CHAMPION_CHANGED | Versi champion berubah selama proses retraining |
| REGISTRATION_NOT_READY | Model terdaftar tetapi belum siap dipromosikan |
| PROMOTED | Alias champion berhasil diperbarui |

## 10. Pengujian dan Validasi

Jalankan pemeriksaan kualitas kode:

```bash
python -m ruff check .
```

Apabila menggunakan virtual environment lokal bernama .venv312:

```bash
python -m ruff check . --extend-exclude .venv312
```

Jalankan seluruh pengujian:

```bash
python -m pytest -q -rs
```

Hasil validasi lokal per 15 Desember 2026:

| Pemeriksaan | Hasil |
|---|---|
| Seluruh pengujian repository | 106 passed |
| Orkestrasi retraining | 15 passed |
| Registry adapter | 6 passed |
| Registry promotion | 8 passed |
| Prediction monitoring | 6 passed |
| Training dan integrasi MLflow | 5 passed |
| Ruff seluruh repository | All checks passed |
| Dependency check | No broken requirements found |
| Failed tests | 0 |
| Warnings | 15 |

Jumlah 106 pengujian merupakan total pengujian seluruh repository, termasuk komponen yang dikerjakan anggota kelompok lainnya.

### 10.1 Pengujian MLflow Terisolasi

Pengujian integrasi menggunakan database SQLite dan direktori artefak sementara.

Model challenger menggunakan Random Forest sungguhan yang dilatih pada dataset sintetis.

Skenario yang berhasil divalidasi:

1. RETAIN: challenger disimpan pada MLflow tanpa mengganti champion.
2. PROMOTION_DISABLED: challenger memenuhi kriteria tetapi izin promosi dinonaktifkan.
3. PROMOTED: challenger berhasil didaftarkan, alias champion diperbarui, dan model baru berhasil dimuat untuk melakukan prediksi.

Champion baseline pada pengujian promosi menggunakan DummyClassifier yang hanya digunakan dalam lingkungan pengujian.

Pengujian tersebut tidak mengubah champion atau registry produksi proyek.

## 11. Integrasi Antar Komponen

| Komponen | Bentuk Integrasi |
|---|---|
| K1 | Penyedia data referensi, training, dan batch data baru |
| K2 | Penyedia estimator, preprocessing, dan konfigurasi training |
| K3 | Penyedia champion melalui MLflow Model Registry |
| K4 | Penyedia prediction log untuk monitoring |
| K5 | Penyedia mekanisme CI/CD dan pengujian pipeline |
| K6 | Penyedia laporan monitoring dan keputusan retraining |
| K7 | Pelatihan ulang, evaluasi, logging, registrasi, dan mekanisme promosi |

## 12. Keterbatasan dan Tindak Lanjut

1. Champion produksi K3 belum tersedia berdasarkan laporan registrasi terakhir pada branch main.
2. Prediction log aktual belum tersedia pada saat validasi.
3. Evaluasi performa produksi membutuhkan label aktual dan baseline Recall yang valid.
4. Laporan evaluasi K2 belum menyediakan run ID per model yang dibutuhkan untuk verifikasi konfigurasi.
5. Registrasi dan promosi aktual telah diuji pada registry terisolasi, tetapi belum menggunakan champion produksi.
6. Promosi otomatis pada CLI produksi masih dinonaktifkan.
7. Pemeriksaan versi champion belum menggunakan penguncian transaksi untuk promosi bersamaan.
8. Pembaruan model pada layanan API setelah promosi masih membutuhkan integrasi deployment.
9. Identitas batch, versi data, dan mekanisme pencegahan pemrosesan batch berulang perlu diperkuat untuk penggunaan produksi berkelanjutan.
10. Kompatibilitas Python 3.11 pada GitHub Actions perlu dikonfirmasi melalui Pull Request.
11. Penjadwalan monitoring dan retraining otomatis belum diintegrasikan sebagai workflow produksi berkala.
12. Verifikasi kelulusan CI untuk promosi belum terhubung secara otomatis.

## 13. Riwayat Implementasi

| Commit | Deskripsi |
|---|---|
| 9a7ba35 | Integrasi orkestrasi monitoring K6 dan retraining K7 |
| f4f533d | Integrasi prediction log K4 dengan monitoring K6 |
| 51a1fef | Integrasi champion loader dan validasi training challenger K7 |
| ff84d4c | Integrasi registrasi dan promosi challenger melalui MLflow |

## 14. Kesimpulan

Komponen K6 dan K7 telah menyediakan mekanisme monitoring data drift, evaluasi performa, penentuan trigger retraining, pelatihan challenger, evaluasi kelayakan promosi, serta registrasi model melalui MLflow.

Validasi lokal menghasilkan 106 pengujian lulus. Mekanisme registrasi dan pembaruan alias champion juga telah berhasil diuji menggunakan model sungguhan dan registry SQLite terisolasi.

Pada dataset aktual, seluruh nilai PSI berada di bawah ambang monitoring sehingga retraining tidak dijalankan.

Validasi produksi secara menyeluruh masih membutuhkan champion yang valid, prediction log berlabel, konfigurasi training yang terverifikasi, serta integrasi deployment dan CI/CD lanjutan.
