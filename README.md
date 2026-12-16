# Kasus B: Sentimen Ulasan Video Games (MLOps)

**Ahmad Fauzan (24110500007)** | Sains Data, Universitas Cakrawala | Mata Kuliah MLOps

Model klasifikasi sentimen (negatif/positif) untuk ulasan Amazon Reviews 2023 kategori `Video_Games` sampai 31 Desember 2019. Input berupa judul dan teks ulasan, rating 1-2 = negatif, 4-5 = positif, rating 3 dibuang.

## Metode dan Alasan
**TF-IDF (unigram + bigram, 400 ribu fitur) + Logistic Regression** (`class_weight="balanced"`, `C=8`; dilatih di GPU dengan L-BFGS, atau `saga` di CPU kalau GPU tidak ada) dengan threshold keputusan **0,34**.
- Saya bandingkan dengan Dummy dan Complement Naive Bayes. Hasilnya, Logistic Regression unggul jelas di kelas negatif (macro-F1 tuning 0,9418 berbanding 0,8980).
- Bigram menangkap negasi seperti `not worth`, `not bad`, dan `not disappointed`. Selain itu, koefisiennya bisa dibaca langsung sehingga model mudah dijelaskan.
- Model kecil (8 MB) dan inferensinya ringan di CPU, sehingga cocok untuk di-deploy dengan FastAPI di VPS 2 GB pada pertemuan berikutnya.
- **Judul template Amazon** (`Five Stars`, `One Star`) dikosongkan sebelum masuk model. Judul ini membocorkan rating dan muncul di 21-43% ulasan tahun 2014-2018, padahal di 2019 hanya 0,03%. Model yang memakai judul ini terlihat lebih bagus di data 2018 (0,9493), tetapi keunggulannya hilang di ulasan tanpa judul template (0,9409 berbanding 0,9418).
- `C` dan threshold dipilih di data tuning 2018 untuk memaksimalkan macro-F1, tanpa melihat data validasi.

## Cara Membagi Data
Pembagian dilakukan **berdasarkan waktu**, bukan acak:

| Bagian | Periode | Jumlah |
|---|---|---|
| Train (seleksi model) | s.d. 2017 | 2.010.818 |
| Tuning (model, `C`, threshold) | 2018 | 350.311 |
| Train final | s.d. 2018 | 2.361.129 |
| **Validasi** | **2019** | **416.844** |

Model ini akan menilai ulasan yang datang setelah data latihnya, sehingga split berdasarkan waktu mensimulasikan kondisi produksi dengan jujur. Random split justru akan mencampur ulasan 2019 ke data latih. Selain itu, distribusi data juga berubah antar tahun (contohnya judul template tadi), dan validasi di tahun terakhir ikut menguji ketahanan model terhadap perubahan tersebut. Sebelum dibagi, duplikat (`user_id`, `parent_asin`, `text`) dibuang sebanyak 35.824 baris.

## Skor di Data Validasi (2019)
| Metrik | Skor |
|---|---|
| **Macro-F1** | **0,9489** |
| F1 negatif / F1 positif | 0,9161 / 0,9817 |
| Macro-F1 pada threshold 0,5 | 0,9433 |
| Dummy (selalu positif) | 0,4519 |

Macro-F1 per bulan di 2019 stabil di 0,945-0,953, dan angka ini saya pakai sebagai acuan awal untuk monitoring.

## Struktur dan Cara Menjalankan
```
Kasus_B_Sentimen_Ulasan_Video_Games.ipynb   notebook utama (jalan dari atas ke bawah)
src/sentiment_utils.py                      preprocessing yang dipakai saat training dan inference
src/gpu_logreg.py                           Logistic Regression L2 di GPU (PyTorch), hasilnya dikonversi ke sklearn
app/                                        layanan FastAPI + halaman demo
models/sentiment_model_v1.pkl               model asli (pipeline + threshold + metadata)
models/sentiment_model.joblib               hasil ekspor .joblib (yang dipakai layanan)
scripts/export_joblib.py                    ekspor .pkl -> .joblib di environment yang di-pin
scripts/verify_joblib.py                    bukti ekspor setia kepada model asli
scripts/smoke_api.py                        uji end-to-end kontrak API
reports/                                    metrics.json, joblib_export.json, joblib_verification.json
```
```bash
pip install -r requirements.txt
# GPU NVIDIA (opsional, jauh lebih cepat; RTX 50-series butuh build CUDA 12.8):
pip install torch --index-url https://download.pytorch.org/whl/cu128
jupyter nbconvert --to notebook --execute Kasus_B_Sentimen_Ulasan_Video_Games.ipynb
```
Notebook mengunduh data mentah (814 MB) otomatis ke `data/` lalu membacanya per baris. Satu kali run penuh memakan waktu sekitar 13 menit dengan GPU, dengan puncak RAM **9,8 GB** (diuji di laptop 28 thread CPU, RAM 24 GB, RTX 5060 8 GB). Puncak itu terjadi saat matriks TF-IDF dirakit, bukan saat training.

Kalau RAM lebih kecil dari itu, turunkan `N_JOBS` di sel setup (8 → 4 menghemat sekitar 0,7 GB karena tiap worker membawa salinan Python + vectorizer, dengan waktu vektorisasi sekitar 1,5x lebih lama), atau kecilkan `VOCAB_SAMPLE` (400 ribu → 200 ribu). Menurunkan `max_features` tidak banyak menolong: pada percobaan 400 ribu vs 100 ribu fitur, jumlah nilai tak-nol hanya turun 8% dan macro-F1 tuning turun 0,0018.

```python
import sys, joblib, pandas as pd
sys.path.insert(0, "src")
art = joblib.load("models/sentiment_model.joblib")
p = art["pipeline"].predict_proba(pd.DataFrame({"title": ["Disappointed"], "text": ["Keeps crashing."]}))[:, 1]
print("positif" if p[0] >= art["threshold"] else "negatif")
```

## Ekspor ke `.joblib` dan Verifikasinya

Artifact `.pkl` dibuat oleh **scikit-learn 1.7.2**, sedangkan `.venv` proyek ini berjalan di 1.9.1. Memuatnya memunculkan lima `InconsistentVersionWarning`. Karena itu ekspor dikerjakan di environment terpisah yang di-pin, supaya versi library pembuat dan pemakai artifact sama:

```bash
uv venv --python 3.11 .venv-export
uv pip install --python .venv-export/Scripts/python.exe -r requirements-export.txt
PYTHONPATH=src .venv-export/Scripts/python.exe scripts/export_joblib.py
PYTHONPATH=src .venv-export/Scripts/python.exe scripts/verify_joblib.py --rows 5000
```

`verify_joblib.py` memuat `.pkl` dan `.joblib`, memprediksi baris validation 2019 yang sama, lalu menulis `reports/joblib_verification.json`. Hasil run terakhir: **kesesuaian label 100,0000% (5.000/5.000)**, selisih skor maksimum **0,000e+00**, latensi **0,113 ms/baris**. Angka ini yang menjadi bukti pada item pertama tugas (export model, verifikasi inferensi), bukan sekadar klaim.

## Layanan API dan Halaman Demo

```bash
# dev
PYTHONPATH=".:src" ./.venv-export/Scripts/python.exe -m uvicorn app.main:app --port 8077
# atau container (runtime di mesin ini: Kiri, bukan Docker Desktop)
docker compose up -d --build
```

Halaman: `http://127.0.0.1:8000/` · Swagger: `/docs` · Health: `/health`

| Endpoint | Kunci | Keterangan |
|---|---|---|
| `POST /predict` | `x-api-key` | Satu ulasan. `text` **wajib**, `title` opsional. `?fields=label,score` memangkas respons |
| `POST /predict/batch` | `x-api-key` | Berkas CSV/TSV/XLSX/XLS. `?format=json` pratinjau, `?format=csv` unduhan. Bisa timpa `text_column`/`title_column` |
| `POST /batch/columns` | `x-api-key` | Kolom terdeteksi, untuk pemilih kolom di halaman |
| `GET /health` | — | Status dan metadata artifact |
| `GET /ui/config` | — | Konfigurasi halaman demo |

Kunci statis diambil dari `SENTIMENT_API_KEY` (default `kelas-mlops-2026`). Halaman demo **sengaja** memakai endpoint publik yang sesungguhnya, jadi mengosongkan kolom kunci akan menampilkan respons **401** — itu bagian dari demo keamanan, bukan bug. Konsekuensinya kunci terbaca di source halaman; dapat diterima untuk kunci kelas statis, tapi jangan dipakai untuk rahasia sungguhan.

Batas layanan: **5.000 baris** dan **25 MB** per berkas. Berkas yang lebih besar ditolak dengan pesan yang menyebut jumlah baris sebenarnya, bukan dipotong diam-diam.

### Tracking ke MLflow

Setiap `/predict` dan `/predict/batch` mengirim satu *trace* ke MLflow
(`https://mlflow.chronaxis.site`, experiment `sentiment-predict`: span `predict`
dan `predict_batch`) berisi input dan output model. Desain dan keputusan
lengkapnya ada di `docs/mlflow-tracing-design.md`.

- SDK: `mlflow-tracing==3.18.1` di `requirements-deploy.txt` (hanya tracing,
  disamakan dengan server; jangan co-install dengan paket `mlflow` penuh).
- Aktivasi lewat env (lihat `.env.example`): `MLFLOW_TRACKING_URI`,
  `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD`,
  `MLFLOW_EXPERIMENT_NAME`. Tanpa `MLFLOW_TRACKING_URI`, tracing no-op.
- Fail-open + async: kalau MLflow mati, prediksi tetap 200; kegagalan hanya
  muncul sebagai warning di log layanan. Bentuk respons API tidak berubah.
- Cek status: `GET /health` punya blok `tracing` (`enabled`, `tracking_uri`,
  `experiment`, `experiment_ready`, `last_error`). `experiment_ready: false` +
  `last_error` 401 = kredensial salah; `enabled: false` = `MLFLOW_TRACKING_URI`
  kosong atau SDK tidak terpasang.
- Di Dokploy, layanan predict memakai `MLFLOW_TRACKING_URI=http://mlflow:5000`
  (internal `dokploy-network`). Kalau nama host itu tidak ter-resolve dari
  container predict, ganti ke `https://mlflow.chronaxis.site` (fallback desain
  D5). Stack MLflow-nya ada di `deploy/mlflow/`.

Uji kontrak API (33 pemeriksaan) terhadap server yang benar-benar berjalan:
```bash
PYTHONPATH=".:src" ./.venv-export/Scripts/python.exe scripts/smoke_api.py --base http://127.0.0.1:8077
```

### Bahasa masukan: baca ini sebelum menilai akurasi

**Model ini hanya dilatih pada ulasan video game berbahasa Inggris** (dataset Amazon Reviews). Halaman demo menampilkan panduan ini di atas formulir dan di atas area unggah: **pakai bahasa Inggris**. Bahasa lain tetap diterima dan tidak diblokir, tetapi akurasinya tidak dijanjikan.

Angka di bawah berasal dari `scripts/test_bahasa.py` (`reports/bahasa_verification.json`), bukan dugaan:

| Jenis teks | Benar | Akurasi |
|---|---|---|
| Inggris (kontrol) | 6/6 | **100%** |
| Campuran Indonesia + istilah game Inggris | 7/8 | **87,5%** |
| Indonesia murni (tanpa istilah Inggris) | 3/6 | **50%** — setara tebakan |

Penyebabnya bukan "kurang pintar", tapi mekanis. TF-IDF hanya menghitung kata yang ada di kosakata training. Kalau sebuah ulasan tidak memuat **satu kata pun** dari kosakata itu, seluruh fiturnya nol, sehingga model hanya menyisakan intercept-nya dan mengembalikan angka **yang sama persis untuk semua teks** (base rate = `0,7094`, karena 82% ulasan training berbintang 4-5). Karena 0,7094 > ambang 0,34, semua teks seperti itu otomatis dilabeli **positif**. Ulasan Indonesia berbunyi "sampah, buang-buang uang" pun keluar positif.

Karena itu layanan **memberi tahu** alih-alih diam: bila tidak ada satu kata pun dikenali, respons `/predict` menyertakan

```json
"warning": "Tidak ada kata yang dikenali model pada teks ini. ..."
```

Batch melaporkan `summary.unknown` (jumlah baris seperti itu) dan menambahkan kolom `unknown` pada CSV yang diunduh. Di halaman, peringatan yang sama muncul di bawah panel hasil.

**Saran praktis:** tulis ulasan dalam bahasa Inggris, atau bahasa Indonesia yang tetap memakai istilah game umum (`game`, `story`, `gameplay`, `graphics`, `crash`, `bug`, `soundtrack`, `boring`, `grinding`, `update`). Campuran seperti itu masih terbaca benar 87,5%. Kalau memang butuh klasifikasi Indonesia murni, model harus dilatih ulang dengan data berbahasa Indonesia — itu di luar cakupan tugas ini.

### Catatan soal `score`

`score` adalah **P(positif)** dari `predict_proba`, skala 0-1, dan `label` ditentukan oleh ambang 0,34. Contoh di slide kelas menampilkan angka `3,0818`, yang lebih mirip margin keputusan mentah daripada probabilitas; keduanya benar secara teknis, tetapi README ini memakai probabilitas karena lebih mudah dibaca bersama ambang.

### Deployment ke VPS 2 GB

Tiga jalur tersedia: `Dockerfile` + `compose.yaml` (diuji lewat runtime Kiri), unit systemd `deploy/sentiment-api.service` (tanpa Docker), atau jalankan `uvicorn` langsung. Ketiganya memasang `requirements-deploy.txt` yang mengunci scikit-learn 1.7.2. Salin `.env.example` menjadi `.env` dan ganti `SENTIMENT_API_KEY` sebelum dipakai.

**Untuk server publik, set `SENTIMENT_UI_KEY_HINT=0`.** Dengan nilai default `1`, `/ui/config` membagikan kunci API ke halaman demo supaya header dan 401 bisa diperagakan saat presentasi kelas. Di domain publik itu berarti setiap pengunjung mendapat kunci Anda. Dengan `0`, halaman meminta kuncinya diketik sendiri.

Dokploy (`mlops.chronaxis.site`): ikuti `docs/deploy-dokploy.md`. Ringkasnya — Application → Dockerfile → env var di atas → domain dengan Container Port `8000` → Let's Encrypt. Urutan DNS-nya penting: **grey cloud dulu sampai sertifikat terbit, baru orange cloud + SSL mode Full (strict)**, karena Let's Encrypt memakai HTTP-01 di port 80 dan proxy yang menyala lebih dulu membuat tantangan itu tidak pernah sampai ke server.

Koleksi Postman untuk tugas ada di `data/postman_collection.json`, contoh berkas di `data/contoh_ulasan.csv`.

