# Deploy ke Dokploy — mlops.chronaxis.site

Panduan langkah-per-langkah untuk menaikkan layanan sentimen ke Dokploy dengan
domain `mlops.chronaxis.site`. Ditulis untuk kondisi server Anda saat ini:
DNS `chronaxis.site` dikelola **Cloudflare** dan subdomain sudah proxied
(orange cloud).

---

## 0. Yang sudah disiapkan repo ini

| Kebutuhan Dokploy | Status di repo |
|---|---|
| `Dockerfile` | ada, `python:3.11-slim`, non-root uid 10001, listen `0.0.0.0:8000` |
| `.dockerignore` | ada — konteks build turun dari **1,4 GB → ~16 MB** |
| Port aplikasi | `8000` (dipakai di field *Container Port* Dokploy) |
| Healthcheck | `GET /health` (dipakai Docker + bisa dipakai Dokploy) |
| Env var | `SENTIMENT_API_KEY`, `SENTIMENT_UI_KEY_HINT`, `SENTIMENT_MODEL_PATH` |
| Model artifact | `models/sentiment_model.joblib` (8,1 MB) ikut di-commit |
| Ukuran image | **238 MB** (terukur, bukan perkiraan) |

---

## 1. Buat kunci API (jangan pakai nilai demo)

Kunci demo `kelas-mlops-2026` tertulis di repo publik, jadi tidak layak untuk
domain publik. Buat yang acak:

```bash
openssl rand -hex 24
```

Simpan hasilnya; dipakai di langkah 4.

---

## 2. Pilih jenis layanan Dokploy

Ada dua jalur. **Pakai Application (Dockerfile)** — paling sedikit bagian yang
bisa salah, dan tidak perlu menambah label Traefik sendiri.

| | Application + Dockerfile | Docker Compose |
|---|---|---|
| Domain | diatur di tab **Domains** (UI) | label Traefik manual di `compose.yaml` |
| Network `dokploy-network` | otomatis | harus ditambah manual |
| `container_name` | tidak ada | Dokploy melarangnya — sudah dihapus dari `compose.yaml` |
| Cocok untuk | satu container, kasus ini | banyak container sekaligus |

Kalau Anda tetap memilih Compose, langkah 3 diganti: pilih **Compose**, Compose
Path `./compose.yaml`, lalu tambahkan `dokploy-network` + label Traefik sesuai
[docs Dokploy](https://docs.dokploy.com/docs/core/docker-compose/example).

---

## 3. Buat Application

1. Dokploy → **Create Service** → **Application**.
2. Tab **General**:
   - **Name**: `sentimen-video-games`
   - **Provider**: `GitHub`
   - **Repository**: `AhmadFauzanZW/sentimen-ulasan-video-games`
   - **Branch**: `master`
   - **Build Path**: `/`
3. Tab **Build**:
   - **Build Type**: `Dockerfile`
   - **Dockerfile Path**: `Dockerfile`
   - **Docker Context Path**: `.`
4. **Save**.

> Repo ini **public**, jadi tidak perlu menambahkan Deploy Key. Kalau nanti
> dijadikan private, Dokploy butuh GitHub App atau SSH key.

---

## 4. Isi environment variable

Tab **Environment** — tempel persis seperti ini (ganti nilai kuncinya):

```env
SENTIMENT_API_KEY=<hasil openssl rand -hex 24 dari langkah 1>
SENTIMENT_UI_KEY_HINT=0
SENTIMENT_MODEL_PATH=models/sentiment_model.joblib
```

`SENTIMENT_UI_KEY_HINT=0` penting: tanpa itu, `/ui/config` membagikan kunci API
ke setiap pengunjung halaman, dan halaman akan mengisinya otomatis. Dengan `0`,
halaman meminta pengguna mengetik kunci sendiri — perilaku yang benar untuk
domain publik.

Opsional — pencatatan trace ke MLflow (lihat `docs/mlflow-tracing-design.md`).
Tanpa variabel ini layanan tetap jalan normal (tracing no-op):

```env
MLFLOW_TRACKING_URI=http://mlflow:5000
MLFLOW_TRACKING_USERNAME=admin
MLFLOW_TRACKING_PASSWORD=<sama dengan MLFLOW_AUTH_ADMIN_PASSWORD di stack mlflow>
MLFLOW_EXPERIMENT_NAME=sentiment-predict
```

`MLFLOW_TRACKING_URI` memakai nama **service compose** `mlflow` di
`dokploy-network` (Host header `mlflow:5000` sudah diizinkan di
`deploy/mlflow/docker-compose.yaml`). Jangan pakai nama resource Dokploy seperti
`mlops-mlflow-fg014b` — itu bukan nama DNS dan gagal dengan
`Name or service not known`. Kalau `getent hosts mlflow` dari Open Terminal
container predict tidak menghasilkan apa-apa, pakai URL publik
`https://mlflow.chronaxis.site` (tidak perlu ubah apa pun di sisi MLflow).

Simpan, lalu klik **Deploy**. Pantau tab **Deployments** sampai hijau.

---

## 5. Arahkan domain (bagian paling rawan)

DNS Anda sudah proxied Cloudflare. **Dokploy memakai Let's Encrypt dengan
HTTP-01 challenge di port 80**, dan itu tetap bekerja di belakang Cloudflare
selama urutan di bawah diikuti.

### 5a. Pastikan A record menunjuk IP VPS

Di Cloudflare → DNS → Records, pastikan ada:

| Type | Name | Content | Proxy status |
|---|---|---|---|
| A | `mlops` | `<IP publik VPS Dokploy>` | **DNS only (grey cloud)** dulu |

**Ubah ke grey cloud sementara.** Ini langkah yang paling sering dilewatkan:
kalau record masih orange saat sertifikat diminta, Let's Encrypt memvalidasi ke
Cloudflare, bukan ke server Anda, dan sertifikat gagal terbit.

Verifikasi dari mesin Anda sebelum lanjut:

```bash
dig +short mlops.chronaxis.site
```

Harus keluar **IP VPS Anda**. Kalau yang keluar IP Cloudflare
(`104.x`/`172.67.x`), proxy masih aktif.

### 5b. Tambah domain di Dokploy

Tab **Domains** → **Add Domain**:

| Field | Nilai |
|---|---|
| **Host** | `mlops.chronaxis.site` |
| **Path** | `/` |
| **Container Port** | `8000` |
| **HTTPS** | ON |
| **Certificate Provider** | `letsencrypt` |

**Create**. Tunggu ±10 detik, lalu cek sertifikat sudah terbit:

```bash
curl -sI https://mlops.chronaxis.site/health | head -3
```

### 5c. Nyalakan kembali Cloudflare proxy

Setelah HTTPS berfungsi, baru ubah record kembali ke **Proxied (orange cloud)**.
Lalu di Cloudflare → **SSL/TLS → Overview** → pilih **Full (strict)**.

**Jangan pakai `Flexible`.** Mode itu membuat Cloudflare menghubungi server
lewat HTTP, sementara Traefik memaksa redirect ke HTTPS — hasilnya
`ERR_TOO_MANY_REDIRECTS`.

Kalau Anda ingin melewati kerumitan renewal, alternatifnya: buat **Cloudflare
Origin CA certificate** (SSL/TLS → Origin Server, berlaku sampai 15 tahun), lalu
unggah di Dokploy tab **Certificates** dan set domain's Certificate Provider ke
certificate tersebut. Dengan begitu tidak ada lagi HTTP-01 yang bisa gagal.

### Kenapa tidak sekaligus orange cloud?

`Full (strict)` mewajibkan server menyajikan sertifikat yang valid untuk
hostname itu. Sertifikat itu belum ada sebelum Let's Encrypt berhasil. Jadi
urutannya harus: **grey → terbitkan → orange**. Membalik urutan adalah penyebab
paling umum "sertifikat tidak pernah terbit" di Dokploy.

---

## 6. Verifikasi setelah live

Ganti `KUNCI` dengan kunci dari langkah 1.

```bash
# 1. Layanan hidup dan model termuat
curl -s https://mlops.chronaxis.site/health

# 2. Kunci TIDAK boleh bocor ke halaman
curl -s https://mlops.chronaxis.site/ui/config | grep -o '"api_key":[^,]*'
#    harus: "api_key":null

# 3. Tanpa kunci → 401
curl -s -o /dev/null -w "%{http_code}\n" -X POST \
  -H "Content-Type: application/json" \
  -d '{"text":"Great game"}' \
  https://mlops.chronaxis.site/predict
#    harus: 401

# 4. Dengan kunci → prediksi
curl -s -X POST https://mlops.chronaxis.site/predict \
  -H "Content-Type: application/json" \
  -H "x-api-key: KUNCI" \
  -d '{"text":"Absolutely brilliant game, the story and soundtrack are superb."}'
#    harus: "label":"positif"

# 5. Smoke suite lengkap terhadap domain publik
SENTIMENT_API_KEY=KUNCI python scripts/smoke_api.py --base https://mlops.chronaxis.site

# 6. Halaman demo
#    buka https://mlops.chronaxis.site/ — drawer "Kunci API" harus terbuka
#    dengan status "perlu diisi", bukan terisi otomatis.
```

---

## 7. Kalau gagal

| Gejala | Penyebab | Perbaikan |
|---|---|---|
| Build lambat / konteks besar | `.dockerignore` tidak terbaca | pastikan ada di root dan Build Path `/` |
| Container restart terus | model tidak ditemukan | cek `SENTIMENT_MODEL_PATH`, dan log: `docker service logs` |
| **404 dari Traefik** | tidak ada router yang cocok dengan hostname | cek Host persis `mlops.chronaxis.site`, tanpa `https://` |
| **526** (Cloudflare) | sertifikat origin belum valid | ulangi 5a–5b dengan grey cloud |
| **ERR_TOO_MANY_REDIRECTS** | Cloudflare `Flexible` + HTTPS Dokploy ON | ganti ke **Full (strict)** |
| Sertifikat tidak terbit | record masih orange saat permintaan | set grey, hapus & buat ulang domain, atau restart Traefik |
| `/docs` memakai URL http | proxy tidak meneruskan header | sudah normal untuk HTTPS; jalankan lewat domain, bukan IP |
| `api_key` masih muncul di `/ui/config` | `SENTIMENT_UI_KEY_HINT` tidak di-set | set `0` lalu redeploy |

---

## 8. Memori

Server 2 GB. Model + pandas + FastAPI memakai ±350–450 MB saat menganggur,
dan naik saat batch besar diunggah (berkas maksimal 25 MB, 5.000 baris).

Batas aman untuk satu container: **1200 MB** — sudah dipasang di `compose.yaml`
(`deploy.resources.limits.memory`). Untuk jalur **Application**, set di
Dokploy → **Advanced → Resources**:

```
Memory Limit: 1200 MB
Memory Reserve: 256 MB
```

Tanpa batas ini, satu unggahan besar bisa membuat kernel OOM-killer mematikan
container lain di server yang sama.
