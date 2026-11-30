# PROPOSAL PROYEK AKHIR MLOps : MILESTONE 1 (M1)
**Implementasi End-to-End MLOps Pipeline untuk Prediksi Kegagalan Mesin Industri Menggunakan Dataset AI4I 2020**

---

## 1. Nama Anggota Kelompok 9

| Nama | NIM | Peran Utama | Cakupan Komponen |
| :--- | :--- | :--- | :--- |
| Zailani Satria | 123450111 | Data Engineer & CI/CD Engineer | K1 dan K5 |
| Eigi Artamevia | 123450011 | Machine Learning Engineer | K2 dan K3 |
| Feby Angelina | 123450039 | Deployment Engineer | K4 dan Integrasi Sistem |
| Rosalia Siregar | 123450036 | Monitoring & Re-development Engineer | K6 dan K7 |

---

## 2. Rumusan Masalah dan Pengguna Model

* **Latar belakang:** Kegagalan mesin industri dapat menghambat proses produksi, meningkatkan biaya perawatan, dan menyebabkan waktu henti (*downtime*). Pemeriksaan kondisi mesin secara berkala belum selalu mampu memberikan peringatan dini terhadap potensi kegagalan. Oleh karena itu, diperlukan model klasifikasi yang memanfaatkan parameter operasional mesin untuk memperkirakan risiko kegagalan. Penerapan MLOps diperlukan agar model dapat dikelola, diuji, dipantau, dan diperbarui ketika terjadi perubahan kondisi data maupun penurunan performa.
* **Rumusan masalah:** Bagaimana membangun *pipeline* MLOps yang terotomasi dan dapat direproduksi untuk memprediksi kegagalan mesin industri, mulai dari pengelolaan data, pelatihan model, *deployment*, *monitoring*, hingga *retraining*?
* **Tujuan:** Mengimplementasikan siklus MLOps secara *end-to-end* yang mencakup *data versioning*, *experiment tracking*, *model registry*, *deployment*, pengujian otomatis, *monitoring*, dan *retraining*.
* **Pengguna model:** Teknisi, operator produksi, dan tim pemeliharaan mesin sebagai pengguna potensial dalam menentukan prioritas inspeksi dan perawatan. Hasil prediksi digunakan sebagai alat bantu pengambilan keputusan, bukan pengganti pemeriksaan teknis.

---

## 3. Dataset, Sumber, Lisensi, dan Rencana Simulasi Data Baru

* **Dataset utama:** AI4I 2020 Predictive Maintenance Dataset yang bersumber dari UCI Machine Learning Repository. Dataset berbentuk CSV dengan 10.000 observasi dan 14 kolom. Pemeriksaan kualitas data, meliputi nilai kosong, duplikasi, tipe data, dan rentang nilai, akan dilakukan pada tahap validasi data sebelum pelatihan model.  
  * **Sumber:** [UCI Machine Learning Repository - AI4I 2020](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
* **Variabel:** 
  * **Target:** `Machine failure` (`0` = tidak gagal, `1` = gagal).
  * **Fitur prediktor (6 fitur):** `Type`, `Air temperature`, `Process temperature`, `Rotational speed`, `Torque`, dan `Tool wear`.
  * **Kolom yang dikecualikan:** `UDI` dan `Product ID` (identitas), serta `TWF`, `HDF`, `PWF`, `OSF`, dan `RNF` (untuk menghindari *data leakage*).
* **Distribusi target:** Dataset terdiri atas 9.661 observasi ($96,61\%$) berlabel tidak gagal dan 339 observasi ($3,39\%$) berlabel gagal. Distribusi tersebut menunjukkan adanya ketidakseimbangan kelas (*class imbalance*).
* **Lisensi dan keterbatasan:** Creative Commons Attribution 4.0 International (CC BY 4.0). Dataset bersifat sintetis yang merepresentasikan kondisi operasional mesin industri sehingga hasil proyek merupakan simulasi dan tidak secara langsung merepresentasikan seluruh kondisi mesin nyata.
* **Rencana simulasi data baru:** Sebagian dataset akan disisihkan sebagai simulasi data produksi baru dengan proporsi yang disesuaikan berdasarkan kebutuhan pelatihan dan *monitoring*. Simulasi *data drift* dilakukan melalui pemilihan observasi dengan distribusi parameter operasional yang berbeda tanpa mengubah label aslinya. Data simulasi akan disimpan secara terpisah, diberi versi, divalidasi skemanya, serta digunakan untuk pengujian *data ingestion*, *monitoring*, dan *retraining*. Data simulasi tidak dicampurkan ke data uji akhir.

---

## 4. Metrik Evaluasi Utama dan Ambang Minimum Promosi Model

Tugas model adalah klasifikasi biner `Machine failure`. Karena proporsi kegagalan hanya $3,39\%$, akurasi saja tidak cukup untuk menilai model. Metrik utama yang digunakan adalah **Recall** kelas kegagalan, karena model diharapkan mampu menangkap sebanyak mungkin kejadian kegagalan. **F1-score** kelas kegagalan dan **PR-AUC** digunakan sebagai metrik pendukung untuk menilai keseimbangan *precision-recall* dan kemampuan model pada kelas minoritas.

* Pembagian data menjadi *training*, *validation*, dan *test* dilakukan menggunakan metode *stratified split* dengan *random state* tetap agar proporsi kelas terjaga dan hasil dapat direproduksi. Data *test* disimpan untuk evaluasi akhir dan tidak digunakan dalam *tuning*.
* Model yang akan digunakan meliputi **Logistic Regression** sebagai *baseline*, **Random Forest**, dan **XGBoost**. Penanganan ketidakseimbangan kelas akan dilakukan melalui *class weighting* pada data latih tanpa mengubah distribusi data validasi dan *test*.
* Eksperimen akan dilakukan minimal 10 *run* menggunakan MLflow dengan pencatatan parameter, metrik *training* dan *validation*, versi data, Git *commit*, serta artefak model. *Hyperparameter tuning* akan dilakukan untuk memperoleh konfigurasi model terbaik.

### Kriteria Promosi Awal
*(Target proyek, bukan hasil yang sudah dicapai)*

| Kriteria | Ambang Minimum | Alasan |
| :--- | :--- | :--- |
| **Recall kelas failure** | $\ge 0,80$ | Mengurangi kejadian gagal yang terlewat. |
| **F1-score kelas failure** | $\ge 0,70$ | Menjaga keseimbangan *precision* dan *recall*. |
| **PR-AUC** | $\ge 0,60$ | Mengukur kualitas *ranking* pada kelas minoritas. |
| **Validasi pipeline** | Lulus seluruh tes wajib | Memastikan validasi data, *preprocessing*, model, dan API berjalan sesuai rancangan. |

* **Keputusan promosi:** Model dapat dipromosikan ke tahap *deployment* apabila memenuhi seluruh ambang minimum pada data validasi, lolos pengujian *pipeline*, dan memiliki artefak dengan versi yang jelas. Model hasil *retraining* (*challenger*) dapat menggantikan model sebelumnya (*champion*) apabila menunjukkan peningkatan Recall pada data evaluasi yang sama, memenuhi seluruh ambang minimum, dan lolos pengujian *pipeline*. Apabila kriteria tersebut tidak terpenuhi, model *champion* sebelumnya tetap digunakan. Data *test* disimpan secara terpisah untuk evaluasi akhir.

---

## 5. Rencana Arsitektur Pipeline MLOps

* **Alur yang direncanakan:** Arsitektur *pipeline* MLOps dirancang untuk mencakup seluruh siklus pengembangan model, mulai dari pengelolaan data hingga pelatihan ulang:
  1. Dataset AI4I 2020 melalui tahap validasi, *preprocessing*, dan *versioning* (**K1**).
  2. Pelatihan model dan pencatatan eksperimen (**K2**).
  3. Penyimpanan model terbaik dalam *model registry* (**K3**).
  4. Implementasi layanan prediksi menggunakan FastAPI dan Docker (**K4**).
  5. Pengujian otomatis melalui CI/CD (**K5**) untuk menjaga kualitas *pipeline*.
  6. *Monitoring* (**K6**) menggunakan log prediksi dan *batch* data baru untuk mendeteksi perubahan distribusi data dan penurunan performa model.
  7. Pelatihan ulang melalui tahap *re-development* (**K7**) menggunakan data baru berlabel apabila kondisi pemicu terpenuhi, lalu membandingkan hasilnya sebelum dipromosikan.
* **Tools dan fungsi:**
  * **Pemrosesan & Pelatihan Model:** Python, Pandas, Scikit-learn, XGBoost.
  * **Version Control & Data Versioning:** Git, GitHub, DVC.
  * **Experiment Tracking, Registry & Tuning:** MLflow (dengan alias `champion` dan `challenger`), Optuna (*nested runs*).
  * **Deployment & Containerization:** FastAPI, Pydantic (endpoint `/predict` dan `/health`), Docker, Docker Compose.
  * **CI/CD & Code Quality:** GitHub Actions, Pytest, Ruff.
* **Monitoring dan Re-development:** *Monitoring* akan dilakukan menggunakan Evidently dan pengukuran *Population Stability Index* (PSI) dengan membandingkan distribusi data latih dan data produksi baru, serta mengevaluasi performa model ketika label aktual tersedia. *Retraining* akan dilakukan apabila nilai $\text{PSI} > 0,20$ atau Recall menurun lebih dari 5 poin persentase dibandingkan performa referensi. Model hasil *retraining* akan dibandingkan dengan model sebelumnya dan dipromosikan apabila memenuhi kriteria yang telah ditetapkan. API akan memuat model terbaru melalui alias `champion`.
* **Luaran M1:** Dokumen proposal yang mencakup rumusan masalah, pengguna model, informasi dataset, rencana simulasi data baru, metrik evaluasi, kriteria promosi model, dan diagram arsitektur *pipeline*. Implementasi teknis akan dilakukan pada *milestone* berikutnya.

---

**Penggunaan AI:** GPT 6.2