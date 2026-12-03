"""Uji end-to-end layanan sentimen terhadap proses yang benar-benar berjalan.

Menguji kontrak yang dinilai tugas: /predict dengan dan tanpa x-api-key,
?fields=, /predict/batch untuk CSV dan Excel, batas baris, dan 401.

Pakai:
    .venv-export/Scripts/python.exe scripts/smoke_api.py [--base http://127.0.0.1:8077]
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys

import httpx

FAILS: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    mark = "ok  " if condition else "FAIL"
    print(f"[{mark}] {name}" + (f" — {detail}" if detail else ""))
    if not condition:
        FAILS.append(name)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://127.0.0.1:8077")
    parser.add_argument(
        "--key",
        default=os.environ.get("SENTIMENT_API_KEY"),
        help="Kunci API. Default: env SENTIMENT_API_KEY, lalu /ui/config bila server membagikannya.",
    )
    args = parser.parse_args()
    base = args.base.rstrip("/")

    with httpx.Client(base_url=base, timeout=120) as client:
        # ---------------------------------------------------------- health
        health = client.get("/health")
        check("GET /health 200", health.status_code == 200, health.text[:120])
        info = health.json()
        # Server publik tidak membagikan kunci lewat /ui/config, jadi utamakan
        # env var / argumen; fallback ke halaman hanya untuk demo kelas.
        key = args.key or client.get("/ui/config").json().get("api_key")
        check("kunci API tersedia", bool(key), "set SENTIMENT_API_KEY atau pakai --key")
        print(f"     model={info['model_name']} {info['model_version']} "
              f"threshold={info['threshold']} f1={info['validation_macro_f1']}")

        # ----------------------------------------------------------- auth
        anon = client.post("/predict", json={"text": "bagus sekali"})
        check("POST /predict tanpa kunci → 401", anon.status_code == 401, anon.text[:100])

        wrong = client.post("/predict", json={"text": "bagus sekali"},
                            headers={"x-api-key": "salah"})
        check("POST /predict kunci salah → 401", wrong.status_code == 401)

        # -------------------------------------------------------- predict
        headers = {"x-api-key": key}

        positive = client.post("/predict", headers=headers, json={
            "text": "Absolutely brilliant game, the story and soundtrack are superb.",
            "title": "One of the best I have played",
        })
        check("POST /predict (positif) 200", positive.status_code == 200, positive.text[:160])
        pos_body = positive.json()

        negative = client.post("/predict", headers=headers, json={
            "text": "Total waste of money. Crashes constantly and the story is boring.",
        })
        check("POST /predict (negatif) 200", negative.status_code == 200)
        neg_body = negative.json()

        check("label positif benar", pos_body["label"] == "positif", pos_body["label"])
        check("label negatif benar", neg_body["label"] == "negatif", neg_body["label"])
        check("skor dalam 0..1",
              all(0.0 <= b["score"] <= 1.0 for b in (pos_body, neg_body)),
              f"{pos_body['score']} / {neg_body['score']}")
        check("skor positif > negatif", pos_body["score"] > neg_body["score"])
        check("threshold ikut terkirim", pos_body["threshold"] == 0.34, str(pos_body["threshold"]))
        check("model_version ada", bool(pos_body.get("model_version")), str(pos_body.get("model_version")))

        # judul template dimasking: hasil sama dengan tanpa judul
        with_template = client.post("/predict", headers=headers, json={
            "text": "Total waste of money. Crashes constantly and the story is boring.",
            "title": "Five Stars",
        }).json()
        check("judul template 'Five Stars' dimasking",
              abs(with_template["score"] - neg_body["score"]) < 1e-9,
              f"{with_template['score']} vs {neg_body['score']}")

        # ---------------------------------------------------- fields= (D3)
        trimmed = client.post("/predict?fields=label,score", headers=headers,
                              json={"text": "great game"}).json()
        check("?fields= memangkas respons", set(trimmed) == {"label", "score"}, str(sorted(trimmed)))

        bad_field = client.post("/predict?fields=label,nope", headers=headers,
                                json={"text": "great game"})
        check("?fields= menolak nama tak dikenal → 422", bad_field.status_code == 422,
              bad_field.text[:110])

        # ---------------------------------------------------- validasi body
        empty = client.post("/predict", headers=headers, json={"text": ""})
        check("text kosong → 422", empty.status_code == 422)

        # ----------------------------------------------------------- batch
        csv_bytes = (
            "reviewText,title\n"
            "\"A masterpiece, I loved every minute of it.\",\"Amazing\"\n"
            "\"Terrible port, unplayable at launch and still broken.\",\"Broken\"\n"
            "\"Decent but repetitive after a while.\",\"Okay\"\n"
        ).encode("utf-8")

        preview = client.post("/predict/batch?format=json", headers=headers,
                              files={"file": ("ulasan.csv", csv_bytes, "text/csv")})
        check("POST /predict/batch CSV → 200", preview.status_code == 200, preview.text[:160])
        batch = preview.json()
        check("3 baris diprediksi", batch["summary"]["rows"] == 3, str(batch["summary"]["rows"]))
        check("kolom teks terdeteksi reviewText",
              batch["summary"]["text_column"] == "reviewText", batch["summary"]["text_column"])
        check("kolom judul terdeteksi title",
              batch["summary"]["title_column"] == "title", str(batch["summary"]["title_column"]))
        check("jumlah positif+negatif = rows",
              batch["summary"]["positif"] + batch["summary"]["negatif"] == batch["summary"]["rows"])
        check("pratinjau berisi 3 baris", len(batch["preview"]) == 3)

        # CSV unduhan
        download = client.post("/predict/batch?format=csv", headers=headers,
                               files={"file": ("ulasan.csv", csv_bytes, "text/csv")})
        check("POST /predict/batch format=csv → 200", download.status_code == 200)
        check("CSV memuat kolom label & score",
              download.text.splitlines()[0].strip().endswith("label,score")
              or "label" in download.text.splitlines()[0],
              download.text.splitlines()[0] if download.text else "")
        check("CSV punya 4 baris (header + 3)",
              len(download.text.strip().splitlines()) == 4,
              str(len(download.text.strip().splitlines())))

        # kolom Indonesia
        csv_id = "ulasan,judul\n\"Mantap banget, grafiknya keren\",\"Keren\"\n".encode("utf-8")
        detected = client.post("/batch/columns", headers=headers,
                               files={"file": ("ulasan.csv", csv_id, "text/csv")})
        check("POST /batch/columns 200", detected.status_code == 200, detected.text[:120])
        check("kolom 'ulasan' dikenali sebagai teks",
              detected.json()["suggested_text"] == "ulasan", str(detected.json()))

        # CSV satu kolom berisi kalimat bertanda baca.
        # Regresi: csv.Sniffer() pernah menebak '.' sebagai pemisah di sini,
        # sehingga kolom pecah menjadi 'r','vi','wT','xt' dan batch gagal.
        single = (
            "reviewText\n"
            "\"Absolutely brilliant game, superb story.\"\n"
            "\"Total waste of money, boring and buggy.\"\n"
        ).encode("utf-8")
        solo = client.post("/predict/batch?format=json", headers=headers,
                           files={"file": ("satu_kolom.csv", single, "text/csv")})
        check("CSV satu kolom → 200", solo.status_code == 200, solo.text[:160])
        if solo.status_code == 200:
            summary = solo.json()["summary"]
            check("CSV satu kolom: header utuh 'reviewText'",
                  summary["text_column"] == "reviewText", str(summary["text_column"]))
            check("CSV satu kolom: 2 baris terbaca", summary["rows"] == 2, str(summary["rows"]))
            labels = [row["label"] for row in solo.json()["preview"]]
            check("CSV satu kolom: positif lalu negatif",
                  labels == ["positif", "negatif"], str(labels))

        # Excel
        try:
            import pandas as pd
            frame = pd.DataFrame({
                "ulasan": ["Sangat bagus, saya suka.", "Kecewa, banyak bug."],
                "judul": ["Bagus", "Kecewa"],
            })
            buffer = io.BytesIO()
            frame.to_excel(buffer, index=False)
            excel = client.post("/predict/batch?format=json", headers=headers,
                                files={"file": ("ulasan.xlsx", buffer.getvalue(),
                                                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")})
            check("POST /predict/batch XLSX → 200", excel.status_code == 200, excel.text[:160])
            check("XLSX 2 baris", excel.json()["summary"]["rows"] == 2)
        except ImportError:
            print("[skip] pandas tidak tersedia untuk uji Excel")

        # batas baris
        big = ("text\n" + "".join(f'"review number {i} is fine enough"\n' for i in range(5100))).encode()
        over = client.post("/predict/batch?format=json", headers=headers,
                           files={"file": ("besar.csv", big, "text/csv")})
        check("berkas >5.000 baris ditolak dengan angka nyata", over.status_code == 422
              and "5,100" in over.text, over.text[:160])

        # berkas tanpa kolom teks
        unreadable = client.post("/predict/batch?format=json", headers=headers,
                                 files={"file": ("angka.csv", b"a,b\n1,2\n3,4\n", "text/csv")})
        check("berkas tanpa kolom teks → 422", unreadable.status_code == 422,
              unreadable.text[:140])

        # halaman
        page = client.get("/")
        check("GET / menyajikan halaman", page.status_code == 200 and "<h1>" in page.text)
        check("font ter-self-host",
              client.get("/static/fonts/fraunces-latin.woff2").status_code == 200)

        # OpenAPI
        openapi = client.get("/openapi.json")
        check("GET /openapi.json 200", openapi.status_code == 200)
        paths = openapi.json()["paths"]
        check("dokumentasi memuat /predict dan /predict/batch",
              "/predict" in paths and "/predict/batch" in paths, str(sorted(paths)))

    print()
    if FAILS:
        print(f"GAGAL: {len(FAILS)} pemeriksaan — {', '.join(FAILS)}")
        return 1
    print("SEMUA PEMERIKSAAN LULUS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
