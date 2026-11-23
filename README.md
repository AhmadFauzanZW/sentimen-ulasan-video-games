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
models/sentiment_model_v1.pkl               model tersimpan (pipeline + threshold + metadata)
reports/                                    metrics.json, leaderboard tuning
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
art = joblib.load("models/sentiment_model_v1.pkl")
p = art["pipeline"].predict_proba(pd.DataFrame({"title": ["Disappointed"], "text": ["Keeps crashing."]}))[:, 1]
print("positif" if p[0] >= art["threshold"] else "negatif")
```
