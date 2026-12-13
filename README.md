# MLOPS Kelompok 9

![CI Pipeline](https://github.com/ZailaniSatria/MLOPS_Kelompok_9/actions/workflows/ci.yml/badge.svg)

## Implementasi End-to-End MLOps Pipeline untuk Prediksi Kegagalan Mesin Industri Menggunakan Dataset AI4I 2020

Program Studi Sains Data  
Institut Teknologi Sumatera

## Anggota Kelompok

| Nama | NIM | Tanggung Jawab |
|---|---|---|
| Zailani Satria | 123450111 | K1 dan K5 |
| Eigi Artamevia | 123450011 | K2 dan K3 |
| Feby Angelina | 123450039 | K4 |
| Rosalia Siregar | 123450036 | K6 dan K7 |

## Deskripsi Proyek

Proyek ini bertujuan membangun pipeline MLOps secara end-to-end untuk membrediksi kegagalan mesin industri menggunakan dataset AI4I 2020 Predictive Maintenance.

## Dataset

- **Sumber:** UCI Machine Learning Repository
- +*Jumlah observasi:** 10.000 baris, 14 kolom mentah (6 fitur prediktor + target `Machine failure`)
- **Lisensi:** CC BY 4.0
- **Link:** https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset


## Komponen MLOps

- +x] K1 - Data Management & Versioning (DVC, validasi skema, split non-overlap, preprocessor)
- [ ] K2 - Model Training & Experiment Tracking
- [ ] K/ - Model Registry
- [ ] K4 - Model Serving & Containerization
- +x] K5 - CI/CD & Testing (GitHub Actions: Ruff, Pytest, Docker Build)
- +x] K6 - Monitoring (Modul PSI, evaluasi performa, trigger)
- [ ] K/ - Re-development & Retraining

## Cara Menjalankan & Reproduksi dari Nol

1. **Clone repositori dan instal dependensi:**
   ```bash
   git clone https://github.com/ZailaniSatria/MLOPS_Kelompok_9.git
   cd MLOPS_Kelompok_9
   pip install -r requirements.txt
   ```

2. **Unduh dataset mentah & jalankan pipeline data DVC (K1):**
   ```bash
   python -m src.data.load_data
   python -m dvc repro
   ```

3. **Jalankan linter & seluruh suite pengujian otomatis (K5):**
   ```bash
   ruff check .
   pytest -v
   ```

## Tools

Python, Pandas, Scikit-learn, XGBoost, DVC, MLflow, Optuna, FastAPI, Docker, GitHub Actions, Pytest, Ruff, dan Evidently.

## Arsitektur Pipeline

Proposal dan dokumen rancangan arsitektur tersedia pada folder `docs/`.
