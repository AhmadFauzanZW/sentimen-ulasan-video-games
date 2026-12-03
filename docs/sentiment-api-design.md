# Desain: Layanan API Sentimen + Demo UI (Tugas MLOps di kelas)

Dokumen ini adalah hasil *grilling* pra-build. Isinya keputusan yang sudah disepakati, alasan tiap penolakan, dan fakta yang sudah diverifikasi di mesin ini — cukup untuk membangun tanpa menebak lagi.

Tujuan akhirnya satu: memenuhi daftar tugas di slide kelas (export model ke `.joblib`, verifikasi inferensi dengan *sum of features* dan output yang *adjustable*, endpoint `/predict`, keamanan statis `x-api-key`, koleksi Postman/Swagger) **plus** sebuah antarmuka sederhana tempat dosen atau pengguna bisa mengetik ulasan atau mengunggah CSV/Excel dan langsung melihat hasilnya.

---

## Terms

| Term | Definisi | Jangan disebut |
|---|---|---|
| **Model artifact** | Bundel `.joblib` berisi pipeline terlatih, threshold keputusan 0.34, peta label, dan metadata (versi, macro-F1 validasi) | pickle, weights |
| **Sum of features** | Istilah slide untuk satu input agregat yang dikonsumsi endpoint; di sini berupa teks ulasan (`title` opsional + `text`, digabung persis seperti saat training) | feature vector, raw vector |
| **Demo UI** | Satu halaman yang disajikan proses yang sama, tempat pengguna menempel teks atau menjatuhkan berkas CSV/Excel lalu membaca prediksi | frontend app, dashboard |
| **API key** | Kunci statis yang dikirim pada header `x-api-key`; wajib menurut slide | token, bearer |
| **Review sheet** | Arah visual halaman: latar kertas hangat, judul serif, skor ditampilkan seperti rating kritikus, hasil sebagai kartu ulasan bertumpuk | landing page |
| **Batch** | Satu berkas berisi banyak ulasan yang diprediksi dalam satu panggilan tervektorisasi | bulk upload, job queue |

---

## Why

Tugas kelas meminta model **diekspor** dan **dibuktikan masih berjalan**, bukan sekadar dilaporkan akurasinya di notebook. Model yang hanya hidup di dalam notebook tidak bisa dinilai orang lain: tidak ada kontrak input, tidak ada kontrak output, tidak ada cara memanggilnya berkali-kali dengan data baru. Slide juga menuntut dua hal yang mudah dilewatkan — parameter harus dinyatakan wajib atau tidak, dan respons harus *adjustable* — sehingga endpoint yang "asal jalan" tetap dianggap belum menjawab tugas.

Di sisi lain, nilai praktis model ini baru terasa kalau ada yang bisa memakainya. Dosen dan teman sekelas tidak akan menulis `requests.post` untuk mencoba 20 ulasan; mereka akan menempel teks atau mengunggah berkas. Karena itu demo UI bukan hiasan: ia adalah cara memperlihatkan bahwa kontrak API benar-benar bekerja pada data yang tidak disiapkan sebelumnya, termasuk saat kolom teksnya bernama `ulasan`, bukan `reviewText`.

---

## Locked decisions

### D1 — Satu proses FastAPI: API JSON + satu halaman HTML statis di `/` (Q1)

**Keputusan: A.** Satu proses, satu port, tanpa build Node, dan halaman memanggil origin-nya sendiri.

| Opsi | UX | Correct | Risk | Cost |
|---|---|---|---|---|
| **A. FastAPI + halaman HTML vanilla di `/`** | good | good | mixed | good |
| B. FastAPI + Streamlit/Gradio terpisah | good | mixed | mixed | mixed |
| C. FastAPI + SPA React/Vite terpisah | good | good | good | poor |

Alasan menang: satu artefak yang bisa dijalankan dengan satu perintah di VPS 2 GB, tanpa Node dan tanpa langkah build yang bisa gagal saat demo. **Axis terlemahnya `risk`:** halaman ditulis tangan dengan vanilla JS, jadi interaksi yang lebih kaya nanti (riwayat multi-berkas, grafik, penyimpanan hasil) berarti kerja frontend sungguhan, bukan memasang komponen.

Kalah: **B** karena Streamlit tampak seperti Streamlit dan CSS-nya melawan begitu layout ingin dibedakan; biaya runtime-nya juga dua proses. **C** benar secara teknis tapi `cost` buruk — build step, `node_modules`, dan satu port lagi untuk sesuatu yang isinya dua panel dan satu tabel.

**Durable:** sulit dibalik (menentukan layout repo dan jumlah port), mengejutkan tanpa konteks (banyak orang menganggap "ada UI" berarti ada SPA), dan trade-off-nya nyata.

### D2 — Parameter: `text` wajib, `title` opsional, digabung di server (Q2)

**Keputusan: A.** Server menggabungkan `title` dan `text` persis seperti `src/sentiment_utils.build_input` saat training.

| Opsi | UX | Correct | Risk | Cost |
|---|---|---|---|---|
| **A. `text` wajib + `title` opsional, digabung server** | mixed | good | good | good |
| B. Hanya `text` | good | mixed | good | good |
| C. Array `{name, value}` yang dikonkatenasi server | poor | mixed | mixed | poor |

Alasan menang: memenuhi tuntutan slide akan satu parameter wajib (dengan jawaban eksplisit "wajib atau tidak"), sambil mempertahankan sinyal yang benar-benar dipelajari model — 21–43% ulasan 2014–2018 punya judul asli. **Axis terlemahnya `ux`:** field kedua butuh satu baris penjelasan, dan judul template seperti `Five Stars` akan dibuang diam-diam karena training memang memasknya; itu harus ditulis di halaman, bukan dibiarkan mengejutkan.

Kalah: **B** membuang sinyal nyata dan membuat prediksi berbeda dari notebook untuk input yang sama. **C** meniru demo kelas secara literal tapi memaksa klien membentuk array untuk satu string, menambah satu lapis parsing tanpa manfaat.

**Durable:** kontrak request adalah hal yang paling mahal diubah setelah ada klien.

### D3 — Respons *adjustable* lewat `?fields=` berwhitelist (Q3)

**Keputusan: A.** Skema penuh sebagai default, ditambah query `?fields=label,score` untuk memangkas.

| Opsi | UX | Correct | Risk | Cost |
|---|---|---|---|---|
| **A. Skema penuh + `?fields=` berwhitelist** | good | good | mixed | good |
| B. `?detail=min\|full` dengan dua bentuk tetap | good | mixed | good | good |
| C. Tanpa pemangkasan | mixed | good | good | good |

Alasan menang: ini pembacaan literal kata *adjustable*, bisa didemokan langsung di Swagger (`Try it out` lalu lihat respons menyusut), dan skema penuh tetap menjadi default yang terdokumentasi. **Axis terlemahnya `risk`:** nama field menjadi kontrak publik — mengganti `score` menjadi `probability` kelak mematahkan pemanggil yang mengirim `fields=score` tanpa versi cadangan. Karena itu daftar field **wajib** whitelist + satu test yang menelusurinya.

Kalah: **B** hanya dua bundel tetap, jadi pengguna tidak bisa meminta persis `label` + `model_name`. **C** tidak menjawab checklist slide; kode yang bisa diedit bukan perilaku yang bisa didemokan di VPS.

### D4 — Pin `scikit-learn==1.7.2` dan ekspor melalui env yang di-pin (Q6)

**Keputusan: A.** `requirements.txt` di-pin ke 1.7.2; artifact `.joblib` diekspor dari environment tersebut.

| Opsi | UX | Correct | Risk | Cost |
|---|---|---|---|---|
| **A. Pin sklearn 1.7.2, ekspor di env itu** | good | good | good | mixed |
| B. Re-ekspor dari 1.9.1 dan pin 1.9.1 | good | mixed | mixed | good |
| C. Pakai apa pun yang terpasang, warning saja | mixed | poor | poor | good |

Alasan menang: angka macro-F1 0.9489 adalah milik artifact 1.7.2. Pin menjaga angka dan berkas menggambarkan objek yang sama, dan langkah ekspor menjadi tempat pin itu dibuktikan. **Axis terlemahnya `cost`:** perlu membuat/menurunkan environment dan mengulang load, serta mengunci proyek ke sklearn lama sehingga siapa pun yang menjalankan ulang notebook harus memakai pin yang sama.

Kalah: **B** membuang jaminan bahwa prediksi identik dengan yang dilaporkan; setiap selisih harus dijelaskan ulang dan threshold 0.34 dioptimasi pada artifact lain. **C** adalah kegagalan senyap: bekerja di laptop, 500 di VPS.

**Durable:** sulit dibalik (menyentuh environment dan angka yang dilaporkan), mengejutkan (warning-nya tidak terlihat seperti masalah), trade-off nyata.

### D5 — Batch sebagai route kedua `POST /predict/batch` (multipart, `?format=json|csv`, stateless) (Q7)

**Keputusan: A.** Satu unggahan, satu `predict` tervektorisasi untuk seluruh kolom, satu berkas kembali; halaman mengirim berkas yang sama dua kali (sekali untuk pratinjau JSON, sekali untuk unduhan CSV).

| Opsi | UX | Correct | Risk | Cost |
|---|---|---|---|---|
| **A. `POST /predict/batch` multipart + `?format=`** | good | good | mixed | good |
| B. `/predict` menerima array JSON, halaman memecah berkas | good | mixed | mixed | good |
| C. Halaman meloop per baris ke `/predict` | mixed | good | good | poor |

Alasan menang: tanpa job store, tanpa token yang harus dibersihkan, dan tanpa membebani browser dengan ribuan round trip — 5.000 baris menjadi satu panggilan, bukan 5.000 panggilan Python. **Axis terlemahnya `risk`:** ini route kedua yang harus berbagi preprocessing dan post-processing yang **persis sama** dengan `/predict`, dan ia menambah dependensi `python-multipart` + `openpyxl`; tanpa satu fungsi bersama, dua jalur itu akan menyimpang.

Kalah: **B** membuat kontrak `/predict` menerima dua tipe body dan memaksa klien memilih ukuran chunk. **C** secara fungsional benar tapi `cost` buruk: 5.000 round trip untuk pekerjaan yang seharusnya satu operasi dataframe.

### D6 — Halaman memanggil endpoint publik dengan `x-api-key` dari field yang terisi otomatis (Q8)

**Keputusan: B.** Halaman memakai `/predict` dan `/predict/batch` yang sesungguhnya, mengirim header dari field kunci yang sudah terisi dari konfigurasi server.

| Opsi | UX | Correct | Risk | Cost |
|---|---|---|---|---|
| A. Proxy same-origin `/ui/predict`, kunci disuntik server | good | good | good | mixed |
| **B. Panggil endpoint asli + field kunci terisi otomatis** | mixed | good | mixed | good |
| C. Bebaskan request same-origin dari cek kunci | good | poor | poor | good |

Alasan menang: satu jalur kode — halaman benar-benar memakai kontrak publik yang terdokumentasi, header dan 401 sekalian, sehingga mengosongkan field kunci menjadi **demo hidup** persyaratan keamanan, bukan klaim di README. **Axis terlemahnya `risk`:** kunci terbaca di source halaman dan Network tab. Untuk kunci kelas yang statis itu wajar dan harus dinyatakan terus terang; kalau kelak jadi rahasia sungguhan, halaman harus pindah ke opsi A.

Kalah: **A** lebih aman tapi menghapus demo keamanan dari layar dan menambah satu lapis proxy. **C** membocorkan bahwa endpoint tanpa kunci tetap jalan — justru merusak hal yang dinilai.

---

## Routine choices

- **Q4 — Arah visual: review sheet (A).** Latar kertas hangat, judul serif, skor seperti rating kritikus, hasil sebagai kartu ulasan bertumpuk. Cocok dengan subjeknya (pengklasifikasi ulasan) dan tetap terbaca di tangkapan layar. Risikonya: mudah jatuh ke tampilan template kalau spasi dan elemen skor tidak tegas. Bentuk dua panel dipertahankan: input di kiri, hasil di kanan.
- **Q5 — Batch mengembalikan pratinjau + unduhan (A).** Tabel pratinjau 50 baris pertama (label, skor, cuplikan teks) plus tombol **Unduh CSV** untuk berkas penuh. Pratinjau membuktikan kolom yang terbaca benar sebelum pengguna memercayai berkasnya.
- **Q9 — Build + verifikasi lokal, plus Docker (B).** Dockerfile + `compose.yaml` diuji lewat runtime **Kiri** (context `kiri`, server 27.5.1) karena Docker Desktop sudah tidak ada di mesin ini; unit systemd tetap dikirim sebagai jalur cadangan tanpa Docker. Deploy langsung ke VPS **tidak** dilakukan di sesi ini (tidak ada akses SSH).
- **Q10 — Copy Indonesia, nama field Inggris (A).** Label halaman, pesan galat, dan teks bantuan berbahasa Indonesia; nama field yang mencerminkan JSON tetap Inggris (`label`, `score`, `threshold`, `model_name`). Kolom hasil unduhan memakai sufiks Inggris agar cocok dengan kontrak.
- **Q11 — Edge state yang dibangun: A, B, C (tanpa D).** (A) banner 401 dengan field kunci difokuskan, (B) dropdown pemilih kolom teks setelah unggahan, (C) pesan batas baris yang menyebut angka nyata (`berkas berisi 41.2k baris, batas 5.000`). **D (cold start) sengaja tidak dibangun**: artifact dimuat *eager* saat startup, jadi 5 detik load itu habis sebelum ada pengguna membuka halaman.
- **Q12 — Bukti ekspor: `scripts/verify_joblib.py` (A).** Memuat `.pkl` dan `.joblib`, membandingkan prediksi pada N baris validation 2019, menulis `reports/joblib_verification.json` berisi tingkat kesesuaian dan latensi per baris, `exit 1` bila menyimpang. Angkanya wajib dikutip di README dan di slide — berkas JSON sendirian tidak membuktikan apa pun dalam presentasi.

---

## Verified facts

Semua diukur di mesin ini, bukan diasumsikan:

- `models/sentiment_model_v1.pkl` berukuran **8.116.379 byte**; isinya `dict` dengan kunci `pipeline`, `threshold` (0.34), `labels` (`{0: 'negatif', 1: 'positif'}`), `version` (`v1`), `trained_on`, `validated_on`, `validation_macro_f1` (0.9489), `params`, `sklearn_version` (1.7.2).
- Pipeline: `build_input` (`FunctionTransformer`) → `tfidf` (`TfidfVectorizer`) → `clf` (`LogisticRegression`, `C=8.0`, `class_weight='balanced'`, `penalty='l2'`).
- Load dingin **5.07 s**; inferensi **1.3 ms/baris**; `classes_ = [0 1]` sehingga `predict_proba[:, 1]` = P(positif).
- Load memunculkan **5× `InconsistentVersionWarning`** (artifact 1.7.2 vs env 1.9.1) namun tetap memprediksi benar — inilah dasar D4.
- Pipeline mereferensikan `src/sentiment_utils.build_input`, jadi modul itu **wajib** ikut serta di image dan di `PYTHONPATH` saat load.
- `.venv` berjalan di **Python 3.11.15** dengan **sklearn 1.9.1**, joblib 1.6.0, pandas 3.1.1.
- **Belum terpasang** di `.venv`: `fastapi`, `uvicorn`, `pydantic`, `python-multipart`, `openpyxl`. Kelimanya harus dipasang sebelum apa pun bisa dijalankan.
- `jinja2` sudah ada; `httpx` (dibutuhkan `TestClient`) belum.
- Docker context aktif: **`kiri`**, server **27.5.1**, dapat dijangkau lewat CLI `docker`.
- Metrik validation 2019 pada threshold 0.34: macro-F1 **0.9489**, F1 negatif 0.9161, F1 positif 0.9817, akurasi 0.97, `n_valid` 416.844.

---

## Risks

1. **Bocor selisih versi sklearn.** Bila VPS memasang versi lain, artifact bisa gagal unpickle atau memprediksi berbeda. Mitigasi: pin `1.7.2` di `requirements.txt` dan `requirements-deploy.txt`, dan jalankan `verify_joblib.py` di dalam image sebelum container dianggap siap.
2. **Dua jalur prediksi menyimpang.** `/predict` dan `/predict/batch` harus memanggil satu fungsi bersama (`predict_frame`) dan satu builder respons; keduanya diuji dengan teks yang sama untuk memastikan skor identik.
3. **Kolom teks tidak dikenali.** Berkas nyata memakai `reviewText`, `ulasan`, `komentar`, atau kolom pertama tanpa header. Mitigasi: deteksi berbasis daftar kandidat + dropdown manual (Q11-B).
4. **Berkas besar mematikan kotak 2 GB.** Batas baris 5.000 dan batas ukuran unggahan harus eksplisit di server, bukan hanya di UI.
5. **Kunci API terbaca di browser** (konsekuensi D6). Dapat diterima untuk kunci kelas statis; harus dinyatakan di README agar tidak dianggap kelalaian.
6. **Kualitas model pada teks pendek.** Threshold 0.34 dioptimasi pada ulasan panjang; ulasan satu kalimat bisa condong positif. Halaman sebaiknya menampilkan skor, bukan hanya label, supaya ketidakpastian terlihat.
7. **Excel tanpa `openpyxl`.** `.xlsx` akan gagal dengan pesan yang membingungkan bila dependensi tidak ikut terpasang di image.

---

## Deferred

Tidak ada keputusan yang ditunda. Dua hal sengaja dikeluarkan dari lingkup dan dapat dibuka kembali bila diminta:

- **Cold-start state (Q11-D)** — tidak dibangun karena artifact dimuat eager saat startup. Dibuka kembali bila startup loading diubah menjadi lazy.
- **Deploy langsung ke VPS** — butuh akses SSH yang tidak tersedia. Dibuka kembali begitu kredensial ada.

---

## Cakupan bahasa (risiko yang terukur, bukan tersembunyi)

Model dilatih **hanya pada ulasan berbahasa Inggris**. Uji `scripts/test_bahasa.py` pada 20 kalimat: Inggris **6/6**, campuran Indonesia+istilah game **7/8**, Indonesia murni **3/6**. Penyebabnya mekanis: teks tanpa satu kata pun dari kosakata training menghasilkan vektor TF-IDF nol, sehingga skornya selalu sama persis (`0,7094` = base rate) dan otomatis dilabeli positif.

Keputusan: **permukaan API dan halaman melaporkan kondisi ini**, tidak menebak diam-diam. `warning` ada di `/predict`, `summary.unknown` di batch, kolom `unknown` di CSV, `.notice` di panel hasil, dan `.lang-note` ("Pakai bahasa Inggris") di atas formulir maupun area unggah. Bahasa lain tidak diblokir — pengguna tetap bebas memakainya, hanya saja akurasinya tidak dijanjikan. Ambang `0,34` sengaja tidak diubah untuk menutupi masalah ini — ambang disetel pada validation 2019 berbahasa Inggris, bukan pada teks Indonesia.

Kalau kelak butuh bahasa Indonesia sungguhan, jalurnya adalah melatih ulang dengan korpus Indonesia, bukan menyetel ulang ambang. Itu di luar lingkup tugas ini.

## Open threads

- **Bentuk payload contoh di slide kelas** (`Request case_B`) tidak terbaca dari tangkapan layar; nama field request kita (`text`, `title`) adalah keputusan sendiri, bukan salinan contoh dosen. Bila dosen menuntut nama field tertentu, itu penyesuaian kecil di skema Pydantic dan dokumentasi.
- **Apakah `score` berarti probabilitas atau margin keputusan.** Kita memakai P(positif) dari `predict_proba`, konsisten dengan README; contoh di slide menampilkan angka `3.08` yang lebih mirip margin mentah. Perlu satu kalimat penjelas di README agar tidak disalahartikan.
- **Ambang 0.34 vs 0.5** sudah didokumentasikan di README dan tetap dipakai; belum ada permintaan untuk mengeksposnya sebagai parameter request.
