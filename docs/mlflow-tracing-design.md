---
title: "Desain: Tracking request/response /predict ke MLflow"
status: ACTIVE
session: 20261216-074051
grill: "C:/Users/Fauzan/.grill-with-ui/sessions/C-Users-Fauzan-Workbench-College-MLOps-sentimen-video-games/20261216-074051"
---

# Desain: Tracking request/response `/predict` ke MLflow

Dokumen ini hasil *grilling* pra-build untuk menghubungkan layanan predict dan
model sentimen yang sudah berjalan ke MLflow tracking server (`mlflow.chronaxis.site`).

Ringkasnya: setiap permintaan ke `POST /predict` dan `POST /predict/batch` dicatat
sebagai satu **trace** di experiment `sentiment-predict` lewat `mlflow-tracing==3.18.0`
di dalam container predict. Trace memuat input yang diterima (`text`, `title`) dan
output model (`label`, `score`, `threshold`, `model_version`, `latency_ms`,
`warning`) sehingga dosen bisa melihat request dan response dari halaman Traces
MLflow. Pengiriman trace bersifat *fail-open* dan async: prediksi tetap jalan
walau MLflow mati. MLflow dikunci basic-auth (`admin` + password), diakses dari
container predict lewat `http://mlflow:5000` di `dokploy-network`.

---

## Terms

| Term | Definisi | Jangan disebut |
|---|---|---|
| **Trace** | Satu catatan eksekusi permintaan di MLflow; berisi input, output, atribut, dan waktu, tampil di tab Traces | log, event |
| **Span** | Satu unit kerja di dalam trace (`predict`, `predict_batch`) | step, node |
| **Experiment** | Wadah trace/run di MLflow; di sini `sentiment-predict` | project, workspace |
| **Tracking server** | Layanan MLflow di `mlflow.chronaxis.site` (Dokploy, Compose `mlflow` + `postgres`) | MLflow API, backend |
| **Basic-auth** | Login bawaan MLflow (`--app-name basic-auth`) dengan admin dari env | API key MLflow |
| **Fail-open** | Kegagalan mencatat trace tidak menggagalkan prediksi | best-effort logging |
| **Async trace logging** | Pengiriman trace lewat antrean background `mlflow-tracing` (default OSS) | buffer, queue |

---

## Why

Dosen meminta instrumentasi model: setiap hit ke `/predict` harus tercatat di
MLflow apa yang dikirim (parameter/request) dan apa yang dikembalikan (output),
supaya model bisa dipantau dan datanya dipakai untuk evaluasi serta retraining
di iterasi berikutnya. Ini juga syarat yang harus dikirim ke dosen: URL MLflow
beserta username dan password aksesnya
(`CallRecordings/Call_20261209_114034.md`, bagian 55:27–1:05:56 dan 1:16:51–1:17:11).

Layanan predict sudah live di `mlops.chronaxis.site` dengan model `.joblib`
(`models/sentiment_model.joblib`), dan MLflow 3.18.0 sudah live di
`mlflow.chronaxis.site`.

---

## Locked decisions

### D1 — Cakupan endpoint: `/predict` + `/predict/batch`, satu trace per permintaan (Q1)

**Keputusan: B.** `POST /predict` dapat satu trace (span `predict`); `POST /predict/batch`
dapat satu trace per permintaan (span `predict_batch`) berisi ringkasan (jumlah baris,
kolom, distribusi label, `mean_score`, `unknown`) plus maksimal **10 baris contoh**
(teks dipotong 220 karakter). Tidak ada satu span per baris batch.

| Opsi | UX | Correct | Risk | Cost |
|---|---|---|---|---|
| A. Hanya `POST /predict` | good | mixed | mixed | good |
| **B. `/predict` + `/predict/batch`, 1 trace per request (ringkasan + 10 baris)** | good | good | good | good |
| C. 1 span per baris batch (sampai 5.000 span/upload) | mixed | good | poor | poor |

B terbaik atau setara di semua sumbu. A menolak: batch juga jalur inferensi yang
dipakai halaman demo. C menolak: satu upload CSV membanjiri halaman Traces dan
membebani Postgres.

### D2 — Isi trace: teks utuh + field output lengkap (Q2)

**Keputusan: A.** Input disimpan utuh: `text` (sampai batas skema 20.000 karakter)
dan `title` bila ada. Output: `label`, `score`, `threshold`, `model_version`,
`latency_ms`, `warning` (bila `unknown`/bahasa tak dikenali). Atribut span:
`endpoint`, `model_name`, `model_version`, `threshold`, `status`.

| Opsi | UX | Correct | Risk | Cost |
|---|---|---|---|---|
| **A. Teks utuh (maks 20.000 karakter) + title + semua field output** | good | good | mixed | mixed |
| B. Teks dipotong 220 karakter | mixed | mixed | good | good |
| C. Tanpa teks mentah (hash + statistik) | poor | poor | good | good |

Sumbu terlemah A: risiko/ukuran — teks panjang memperbesar Postgres. Ditolak B
karena dosen ingin melihat request apa adanya untuk evaluasi; C karena tidak
memungkinkan menilai isi input.

### D3 — Failure mode: fail-open + async logging (Q3)

**Keputusan: A.** Prediksi selalu mengembalikan hasil normal. Trace dikirim async
(default `mlflow-tracing` di OSS); kalau MLflow mati/lambat, kegagalan hanya
dicatat sebagai warning di log layanan predict, tidak pernah 5xx. Tidak ada mode
sinkron yang menahan respons, dan tidak fail-closed.

| Opsi | UX | Correct | Risk | Cost |
|---|---|---|---|---|
| **A. Fail-open + async logging** | good | good | good | good |
| B. Fail-open + sinkron, timeout 2 detik | mixed | mixed | mixed | mixed |
| C. Fail-closed (503 bila trace gagal) | poor | poor | poor | good |

A terbaik di semua sumbu menurut penilaian grilling. Konsekuensi yang diterima:
trace bisa hilang saat antrean async penuh atau server MLflow mati; itu dicek
lewat log layanan predict, bukan lewat kegagalan request.

### D4 — Akses dosen: basic-auth MLflow aktif, kredensial dibagi (Q4)

**Keputusan: A.** Stack MLflow dijalankan dengan `--app-name basic-auth`,
`MLFLOW_AUTH_ADMIN_USERNAME` + `MLFLOW_AUTH_ADMIN_PASSWORD` di tab Environment
Dokploy, dan kredensial admin yang sama dishare ke dosen bersama URL
`https://mlflow.chronaxis.site`. Layanan predict memakai kredensial itu lewat env
(`MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD`).

| Opsi | UX | Correct | Risk | Cost |
|---|---|---|---|---|
| **A. Basic-auth MLflow aktif, admin + password dishare** | good | good | good | good |
| B. Tetap terbuka, kirim URL saja | mixed | mixed | poor | good |
| C. Cloudflare Access (email login) + service token | mixed | mixed | mixed | mixed |

A satu-satunya yang menjawab permintaan dosen soal username/password dan menutup
URL publik dari penulis trace liar; tanpa container/RAM tambahan. Sumbu terlemah
operasional: user store basic-auth default-nya SQLite di dalam container
(`basic_auth.db`), jadi user yang dibuat manual hilang saat redeploy; admin dari
env dibuat ulang selama store kosong. `/health`, `/static`, `/favicon.ico` tidak
dilindungi auth sehingga healthcheck Docker tetap 200 (terverifikasi di source
`mlflow/server/auth/__init__.py` `_UNPROTECTED_PATH_PREFIXES`).

### D5 — Jalur predict → MLflow: jaringan internal `dokploy-network` (Q5)

**Keputusan: B.** `MLFLOW_TRACKING_URI=http://mlflow:5000`, dengan `mlflow:5000`
(plus `mlflow`) ditambahkan ke `MLFLOW_SERVER_ALLOWED_HOSTS` di Dokploy. Tidak
lewat Cloudflare untuk pengiriman trace.

| Opsi | UX | Correct | Risk | Cost |
|---|---|---|---|---|
| A. URL publik `https://mlflow.chronaxis.site` (env predict) | good | good | good | mixed |
| **B. Internal `http://mlflow:5000` di `dokploy-network` + ALLOWED_HOSTS** | good | good | mixed | good |

Sumbu terlemah B: risiko — alias DNS service compose `mlflow` di
`dokploy-network` belum dibuktikan bisa di-resolve dari container predict dan
perlu redeploy stack MLflow. **Kontingensi**: kalau `getent hosts mlflow` di
container predict gagal, ganti `MLFLOW_TRACKING_URI` ke `https://mlflow.chronaxis.site`
(opsi A) — hanya perubahan env, tanpa ubah kode. A ditolak karena menambah hop
Cloudflare untuk setiap trace walau async menyembunyikan latensinya, dan jalur
internal lebih bersih jika alias benar.

---

## Routine choices

- **Q6 → A**: satu experiment `sentiment-predict` untuk kedua endpoint; nama span
  `predict` (single) dan `predict_batch` (batch). Ditolak: experiment `Default`
  (campur dengan experiment training) dan dua experiment terpisah per endpoint.
- **SDK**: `mlflow-tracing==3.18.0` (bukan paket `mlflow` penuh) ditambahkan ke
  `requirements-deploy.txt`. Paket ini hanya tracing (8 dependensi, ~5 MB) dan
  tidak boleh di-co-install dengan `mlflow` penuh di env yang sama.
- **Env predict** (tab Environment layanan predict): `MLFLOW_TRACKING_URI`,
  `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD`,
  `MLFLOW_EXPERIMENT_NAME=sentiment-predict`. Kode men-autoconfigure tracing dari
  env saat startup; kalau `MLFLOW_TRACKING_URI` kosong, tracing dimatikan dan
  layanan berjalan seperti sebelumnya.
- **Cakupan pencatatan**: permintaan yang lolos validasi dan masuk prediksi
  dicatat; error validasi 422 (body tidak sah) tidak dibuatkan trace; exception
  di handler prediksi dicatat sebagai trace/span berstatus ERROR.
- **Sampling**: 100% permintaan (default `MLFLOW_TRACE_SAMPLING_RATIO=1.0`).
- **Batch contoh**: 10 baris pertama, teks 220 karakter — sama dengan
  `PREVIEW_CHARS` di `app/main.py`.
- **Kredensial admin**: username `admin`; password acak (mis. `openssl rand -hex 24`)
  disimpan sebagai env Dokploy, dishare dosen secara privat.
- **Batas waktu HTTP klien**: `app/tracking.py` memasang default
  `MLFLOW_HTTP_REQUEST_TIMEOUT=3` dan `MLFLOW_HTTP_REQUEST_MAX_RETRIES=0`
  (via `setdefault`, env Dokploy tetap menang) sebelum `mlflow` diimpor. Default
  MLflow 120 detik × 5 retry akan menggantungkan startup/request saat server
  mati — bertentangan dengan D3 fail-open. `set_experiment` diulang paling sering
  sekali per 60 detik selama gagal, dan selama itu span menjadi no-op.
- **Penempatan kode**: modul baru `app/tracking.py` (helper tipis, semua panggilan
  MLflow dibungkus `try/except` dan tidak pernah melempar ke handler), dipanggil
  dari `app/main.py` pada `predict` dan `predict_batch`. Bentuk respons API tidak
  berubah sama sekali.

---

## Verified facts

- MLflow 3.18.0 server menjalankan uvicorn dengan default 4 worker
  (`mlflow/server/__init__.py`: `workers or 4`); stack yang live sudah dirampingkan
  ke `--workers 1` + `MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false` +
  `MLFLOW_SERVER_JOB_ENABLE_PERIODIC_TASKS=false` dan terukur **415 MiB**
  (sebelumnya 2.482 GiB) di `deploy/mlflow/docker-compose.yaml`.
- Ingestion trace tidak bergantung pada job execution: `mlflow/server/handlers.py`
  v3.18.0 tidak memakai flag job untuk route trace; `MLFLOW_SQL_TRACE_ROLLUPS_ENABLED`
  default `False` (`mlflow/environment_variables.py`), jadi mematikan job execution
  tidak memutus Traces.
- `mlflow-tracing==3.18.0` ada di PyPI (requires-python >=3.10); dependensi:
  cachetools, databricks-sdk, opentelemetry-api/proto/sdk, packaging, protobuf,
  pydantic. API manual: `mlflow.set_tracking_uri`, `mlflow.set_experiment`,
  `mlflow.start_span(name=...)`, `span.set_inputs/set_outputs/set_attribute`.
  Docs: jangan co-install dengan paket `mlflow` penuh. Async trace logging default
  `True` di OSS non-notebook; knob: `MLFLOW_ENABLE_ASYNC_TRACE_LOGGING`,
  `MLFLOW_ASYNC_TRACE_LOGGING_MAX_QUEUE_SIZE`, `MLFLOW_ASYNC_TRACE_LOGGING_MAX_WORKERS`,
  `MLFLOW_TRACE_SAMPLING_RATIO`.
- MLflow 3.18 mendukung `--app-name basic-auth`; admin di-bootstrap dari
  `MLFLOW_AUTH_ADMIN_USERNAME` / `MLFLOW_AUTH_ADMIN_PASSWORD` (default
  `basic_auth.ini`: `default_permission = READ`, `database_uri = sqlite:///basic_auth.db`);
  `/health`, `/static`, `/favicon.ico` unprotected.
- Basic-auth juga **wajib** punya `MLFLOW_FLASK_SERVER_SECRET_KEY` (CSRF). Tanpa itu
  `mlflow server` keluar dengan `MlflowException: A static secret key needs to be set
  for CSRF protection` → container crash-loop → Traefik `404 page not found`, sementara
  password admin kosong tetap ditolak (`_validate_bootstrap_admin_password`). Compose
  mengisinya dari `MLFLOW_AUTH_ADMIN_PASSWORD` bila `MLFLOW_FLASK_SERVER_SECRET_KEY`
  tidak di-set.
- Basic-auth membutuhkan `Flask-WTF<2` (`pyproject.toml` extra `auth`;
  `mlflow/server/auth/__init__.py` mengimpor `flask_wtf.csrf`). Image
  `ghcr.io/mlflow/mlflow` hanya `pip install mlflow==$VERSION`, jadi wrapper
  compose ikut memasang `Flask-WTF<2>`. Server tetap uvicorn dengan app factory
  + `--workers 1`; admin di-bootstrap sebelum worker di-spawn
  (`mlflow/server/__init__.py`: `_find_app`, `_bootstrap_basic_auth`).
- **Terbukti end-to-end di lokal (2026-12-16)**: server MLflow 3.18.0 basic-auth
  (`--workers 1`, SQLite) + layanan predict dengan `mlflow-tracing==3.18.1` →
  `POST /predict` dan `POST /predict/batch` menghasilkan trace `predict` /
  `predict_batch` berstatus OK di experiment `sentiment-predict`, dengan
  `mlflow.traceInputs` / `mlflow.traceOutputs` terisi. Kredensial salah → trace
  tidak terkirim, `/health.tracing.last_error` memuat `401 != 200`, dan `/predict`
  tetap 200 (fail-open terbukti).
- **Aturan password**: basic-auth menolak password admin < 12 karakter
  (`_validate_password`: "Password must be at least 12 characters"). Ini muncul
  sebagai crash-loop yang sama seperti secret key kosong.
- Uji fail-open lokal (MLflow tidak bisa dihubungi): `Tracker()` selesai ±2,2 detik
  dan pemanggilan span 0,00 detik. Sebelum timeout/retry dipendekkan, `set_experiment`
  menggantung >120 detik karena default MLflow `MLFLOW_HTTP_REQUEST_TIMEOUT=120`
  dan `MLFLOW_HTTP_REQUEST_MAX_RETRIES=5` — karena itu keduanya dipaksa pendek di
  `app/tracking.py` (lihat Routine choices).
- Layanan predict saat ini: satu proses FastAPI di `app/main.py` (`/predict`,
  `/predict/batch`, `/batch/columns`, `/health`, `/ui/config`, `/`), auth
  `x-api-key`, skema `app/schemas.py` (`MAX_TEXT_CHARS=20_000`,
  `MAX_BATCH_ROWS=5_000`), preview batch 50 baris × 220 karakter,
  `requirements-deploy.txt` pinned (scikit-learn 1.7.2), Dockerfile
  `python:3.11-slim`; image ~238 MB.
- Tahap kelas (transkrip 55:27–1:05:56): tracking request+response dulu; evaluasi,
  feedback/assessment, dan retraining menyusul di sesi berikutnya.
- Repo ini tidak punya doc registry terpisah; daftar dokumen ada di `README.md`.

---

## Risks

- **Alias `mlflow` belum terbukti** dari container predict (D5). Uji dengan
  `getent hosts mlflow` / probe HTTP dari Open Terminal Dokploy; fallback: URL publik.
- **Trace hilang senyap** saat antrean async penuh atau MLflow down (D3); satu-satunya
  jejak adalah warning di log layanan predict.
- **Pertumbuhan Postgres** karena teks utuh per request (D2); volume kelas kecil,
  tapi trace tidak punya retensi otomatis.
- **User store basic-auth ephemeral** (D4): user manual hilang saat redeploy;
  rotasi password admin lewat env hanya berlaku saat store kosong.
- **Kredensial admin penuh** dibagikan ke dosen (D4) — sesuai permintaan kelas;
  kalau nanti perlu read-only, pisah user + persist `basic_auth.db` (volume).
- **Pin versi**: `mlflow-tracing` harus 3.18.x agar cocok dengan server 3.18.0;
  upgrade server = upgrade pin client.
- **Verifikasi**: sesuai preferensi, agen hanya menjalankan review/compile/typecheck
  dan build image; UAT (hit `/predict`, cek Traces, cek login dosen) dijalankan Fauzan.

---

## Deferred

- **Model Registry + alias** (`@Champion`) untuk memilih versi model saat retraining —
  sesi iterasi berikutnya.
- **Evaluasi/feedback (assessment, LLM scoring)** atas trace — disebut dosen untuk
  tahap setelah tracking.
- **Retraining dari data trace** (export trace → dataset tambahan → versi 2).
- **Persistensi user store basic-auth** atau user read-only terpisah untuk dosen.
- **Cloudflare Access / SSO** di depan MLflow.

## Open threads

Tidak ada.
