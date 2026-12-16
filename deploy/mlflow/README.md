# MLflow tracking server (Dokploy)

Definisi stack MLflow yang berjalan di `mlflow.chronaxis.site` (Dokploy →
MLOps/production → service Compose `mlflow`). Disimpan di repo supaya
konfigurasi tidak lagi hanya hidup di panel.

- `docker-compose.yaml` — isi tab **General → Compose Raw** di Dokploy.
- Variabel `${...}` diisi dari tab **Environment** Dokploy. Dua variabel baru
  untuk basic-auth: `MLFLOW_AUTH_ADMIN_USERNAME` (opsional, default `admin`) dan
  `MLFLOW_AUTH_ADMIN_PASSWORD` (wajib, mis. `openssl rand -hex 24`). Variabel
  lama tidak berubah.

## Tampilan ramping (memory 2,48 GiB → target < 1 GiB)

| Perubahan | Alasan |
|---|---|
| `--workers 1` | MLflow 3.18 default 4 worker uvicorn (`workers or 4`), tiap worker proses Python penuh |
| `MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false`, `MLFLOW_SERVER_JOB_ENABLE_PERIODIC_TASKS=false` | Mematikan job runner GenAI (online scoring, trace archival, issue detection) + periodic task yang tidak dipakai tracking klasik |
| `deploy.resources.limits.memory`: mlflow `900M`, postgres `256M` | Mencegah MLflow menelan RAM yang dibutuhkan service predict |
| Postgres `-c shared_buffers=32MB -c max_connections=20 -c work_mem=2MB` | Penyesuaian default Postgres untuk VPS kecil |

Yang hilang: fitur GenAI (job execution, online scoring, trace archival, issue
detection). Experiments, runs, model registry, dan artifact proxy ke Contabo
tetap bekerja.

## Basic-auth + akses internal dari layanan predict

Ditambahkan untuk tracking `/predict` (lihat `docs/mlflow-tracing-design.md`,
keputusan D4 dan D5 di repo layanan):

| Perubahan | Alasan |
|---|---|
| `--app-name basic-auth` + `pip install ... "Flask-WTF<2"` di wrapper | Login wajib untuk UI/API MLflow; admin di-bootstrap dari `MLFLOW_AUTH_ADMIN_USERNAME` / `MLFLOW_AUTH_ADMIN_PASSWORD`. Image `mlflow` belum memuat Flask-WTF, jadi dipasang di wrapper yang sama dengan driver Postgres/S3 |
| `MLFLOW_FLASK_SERVER_SECRET_KEY: ${MLFLOW_FLASK_SERVER_SECRET_KEY:-${MLFLOW_AUTH_ADMIN_PASSWORD}}` | **Wajib**: basic-auth menolak start tanpa secret key CSRF ("A static secret key needs to be set for CSRF protection"). Tanpanya container crash-loop dan Traefik membalas **404 page not found**. Default-nya diturunkan dari password admin supaya tidak perlu variabel panel baru; set `MLFLOW_FLASK_SERVER_SECRET_KEY` sendiri kalau ingin kunci terpisah |
| `MLFLOW_SERVER_ALLOWED_HOSTS` di-append `,mlflow,mlflow:5000` di file | Layanan predict mengirim trace ke `http://mlflow:5000` di `dokploy-network`; Host header-nya `mlflow:5000` (pencocokan exact di MLflow) |

Catatan:

- `/health`, `/static`, `/favicon.ico` tidak dilindungi auth, jadi healthcheck
  Docker tetap 200.
- `basic_auth.db` (SQLite) tersimpan di dalam container: user yang dibuat manual
  hilang saat container dibuat ulang; admin dari env dibuat ulang selama store
  kosong. Rotasi password admin lewat env hanya berlaku bila store kosong.
- Layanan predict juga harus memegang kredensial yang sama lewat
  `MLFLOW_TRACKING_USERNAME` / `MLFLOW_TRACKING_PASSWORD`.

## Verifikasi setelah deploy

1. Log startup hanya memuat satu `Started server process` (bukan empat).
2. Tidak ada lagi `Available backends after discovery` / `Registered ... periodic task`.
3. `curl -s https://mlflow.chronaxis.site/health` → 200; `https://mlflow.chronaxis.site`
   meminta login basic-auth dan bisa dimasuki dengan akun admin.
4. Monitoring Dokploy: memori container tetap rendah (terukur 415 MiB dengan
   `--workers 1`; basic-auth tidak menambah worker).
5. Dari layanan predict: `getent hosts mlflow` (Open Terminal Dokploy) lalu kirim
   satu request `/predict`; trace muncul di experiment `sentiment-predict` tab
   **Traces**. Kalau host internal gagal, fallback: `MLFLOW_TRACKING_URI=https://mlflow.chronaxis.site`.

Kalau `deploy.resources.limits` tidak diterapkan Dokploy, ganti dengan
`mem_limit: 900m` / `mem_limit: 256m` di service yang sama.
