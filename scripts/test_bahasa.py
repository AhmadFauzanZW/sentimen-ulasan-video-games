"""Uji empiris cakupan bahasa: ulasan murni Inggris, campuran, dan murni Indonesia.

Model dilatih hanya pada ulasan Amazon berbahasa Inggris, jadi yang diukur di sini
adalah seberapa jauh model bergantung pada kosakata Inggris yang dikenali.
Jalankan: PYTHONPATH=".:src" ./.venv-export/Scripts/python.exe scripts/test_bahasa.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib
import pandas as pd

ART_PATH = Path("models/sentiment_model.joblib")

CASES = [
    # --- murni Inggris (kontrol) ---
    ("EN", "positif", "One of the best games I have ever played. The story is gripping."),
    ("EN", "negatif", "Total waste of money. It crashes constantly and the story is boring."),
    ("EN", "positif", "The soundtrack alone is worth the price. Combat feels responsive."),
    ("EN", "negatif", "Pay to win garbage. The microtransactions completely ruin the balance."),
    ("EN", "positif", "A masterpiece of world design, still finding new things after a hundred hours."),
    ("EN", "negatif", "Constant stuttering even on a high-end machine. Optimization is a joke."),
    # --- campuran: Indonesia dengan istilah game Inggris (paling realistis) ---
    ("MIX", "positif", "Game ini seru banget, story-nya bagus dan soundtrack-nya keren. Recommended!"),
    ("MIX", "negatif", "Game ini crash terus dan banyak bug. Update terakhir malah bikin makin parah."),
    ("MIX", "positif", "Graphics-nya bagus, gameplay smooth, dan quest-nya tidak membosankan."),
    ("MIX", "negatif", "Boring dan repetitive. Grinding-nya terlalu panjang, aku refund."),
    ("MIX", "positif", "Worth every penny. Combat-nya enak dan world design-nya luar biasa."),
    ("MIX", "negatif", "Pay to win. Microtransaction-nya parah dan balance-nya rusak."),
    ("MIX", "positif", "Salah satu game terbaik, story dan soundtrack-nya superb."),
    ("MIX", "negatif", "Optimization-nya jelek, frame drop terus di PC kencang."),
    # --- murni Indonesia, tanpa istilah Inggris ---
    ("ID", "positif", "Luar biasa. Ceritanya bagus dan aku betah main sampai pagi."),
    ("ID", "negatif", "Sampah. Buang-buang uang, tidak sesuai ekspektasi sama sekali."),
    ("ID", "positif", "Mantap, seru, dan menyenangkan. Pantas dipuji banyak orang."),
    ("ID", "negatif", "Jelek. Mengecewakan, membosankan, dan penuh masalah."),
    ("ID", "positif", "Desainnya indah dan ceritanya menyentuh. Sangat memuaskan."),
    ("ID", "negatif", "Rusak dan tidak bisa dimainkan. Pengalaman yang buruk."),
]


def main() -> None:
    art = joblib.load(ART_PATH)
    pipeline = art["pipeline"]
    threshold = float(art["threshold"])

    # Skor untuk masukan yang tidak dikenali model: hanya intercept (base rate).
    blank = float(pipeline.predict_proba(pd.DataFrame({"title": [""], "text": [""]}))[:, 1][0])

    rows = []
    for lang, expected, text in CASES:
        proba = float(pipeline.predict_proba(pd.DataFrame({"title": [""], "text": [text]}))[:, 1][0])
        label = "positif" if proba >= threshold else "negatif"
        rows.append(
            {
                "lang": lang,
                "expected": expected,
                "label": label,
                "score": round(proba, 4),
                "match": label == expected,
                # Kalau skornya persis sama dengan base rate, model tidak mengenali
                # satu pun kosakata dari teks ini.
                "tak_dikenal": abs(proba - blank) < 1e-9,
                "text": text,
            }
        )

    df = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 62)
    print(df[["lang", "expected", "label", "score", "match", "tak_dikenal", "text"]].to_string(index=False))
    print()

    summary = {}
    for lang in ("EN", "MIX", "ID"):
        part = df[df.lang == lang]
        summary[lang] = {
            "benar": int(part.match.sum()),
            "total": len(part),
            "akurasi": round(float(part.match.mean()), 4),
            "tak_dikenal": int(part.tak_dikenal.sum()),
        }
        print(f"{lang:4} benar {summary[lang]['benar']}/{summary[lang]['total']}  "
              f"akurasi {summary[lang]['akurasi']:.1%}  "
              f"teks tanpa kosakata dikenali: {summary[lang]['tak_dikenal']}")

    print()
    print(f"base rate (masukan kosong): {blank:.4f} -> label "
          f"{'positif' if blank >= threshold else 'negatif'} tanpa membaca apa pun")
    print(f"ambang: {threshold}")

    out = Path("reports/bahasa_verification.json")
    out.write_text(
        json.dumps(
            {"base_rate": round(blank, 4), "threshold": threshold, "summary": summary,
             "rows": df.to_dict(orient="records")},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"laporan: {out}")


if __name__ == "__main__":
    main()
