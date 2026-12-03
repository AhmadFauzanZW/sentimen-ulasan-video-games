"""Verifikasi bahwa ekspor .joblib setia kepada model asli (Q12-A).

Memuat `sentiment_model_v1.pkl` dan `sentiment_model.joblib`, menjalankan
keduanya pada baris validation 2019 yang sama, lalu membandingkan label dan
skor. Hasilnya ditulis ke reports/joblib_verification.json dan menjadi bukti
yang bisa dikutip di README/slide.

Exit code 1 bila ada satu baris pun yang berbeda.

Pakai:
    PYTHONPATH=src .venv-export/Scripts/python.exe scripts/verify_joblib.py [--rows 5000]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC_PKL = ROOT / "models" / "sentiment_model_v1.pkl"
SRC_JOBLIB = ROOT / "models" / "sentiment_model.joblib"
PARQUET = ROOT / "data" / "video_games_until_2019_no3.parquet"
OUT = ROOT / "reports" / "joblib_verification.json"

# Batas validation 2019 dalam epoch milidetik (selaras dengan notebook).
TS_2019_START = 1_546_300_800_000
TS_2019_END = 1_577_836_799_999


def load_split(rows: int, seed: int) -> pd.DataFrame:
    frame = pd.read_parquet(PARQUET, columns=["rating", "title", "text", "timestamp"])
    frame = frame[(frame["timestamp"] >= TS_2019_START) & (frame["timestamp"] <= TS_2019_END)]
    frame = frame[frame["rating"] != 3].reset_index(drop=True)
    if rows < len(frame):
        frame = frame.sample(n=rows, random_state=seed).reset_index(drop=True)
    return frame[["title", "text"]]


def score(pipeline, threshold: float, frame: pd.DataFrame) -> tuple[list[int], list[float], float]:
    started = time.perf_counter()
    proba = pipeline.predict_proba(frame)[:, 1]
    elapsed = time.perf_counter() - started
    labels = (proba >= threshold).astype(int).tolist()
    return labels, proba.tolist(), elapsed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=5000, help="jumlah baris validation yang diuji")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    for path in (SRC_PKL, SRC_JOBLIB):
        if not path.exists():
            print(f"tidak ditemukan: {path.relative_to(ROOT)}", file=sys.stderr)
            return 1

    frame = load_split(args.rows, args.seed)
    print(f"baris uji: {len(frame):,} (validation 2019, rating 3 dibuang)")

    t0 = time.perf_counter()
    old = joblib.load(SRC_PKL)
    t_pkl_load = time.perf_counter() - t0
    t0 = time.perf_counter()
    new = joblib.load(SRC_JOBLIB)
    t_joblib_load = time.perf_counter() - t0

    old_labels, old_scores, t_pkl_pred = score(old["pipeline"], old["threshold"], frame)
    new_labels, new_scores, t_joblib_pred = score(new["pipeline"], new["threshold"], frame)

    label_mismatch = sum(1 for a, b in zip(old_labels, new_labels) if a != b)
    max_delta = max((abs(a - b) for a, b in zip(old_scores, new_scores)), default=0.0)
    agree = 1.0 - label_mismatch / len(frame)
    n = len(frame)

    report = {
        "checked_rows": n,
        "split": "validation 2019 (rating 3 dibuang)",
        "seed": args.seed,
        "label_agreement": round(agree, 6),
        "label_mismatches": label_mismatch,
        "max_probability_delta": round(max_delta, 12),
        "threshold": {"pkl": old["threshold"], "joblib": new["threshold"]},
        "model_version": {"pkl": old.get("version"), "joblib": new.get("version")},
        "sklearn": {
            "pkl_trained_with": old.get("sklearn_version"),
            "joblib_exported_with": new.get("exported_with_sklearn"),
        },
        "timing": {
            "pkl_load_s": round(t_pkl_load, 3),
            "joblib_load_s": round(t_joblib_load, 3),
            "pkl_predict_s": round(t_pkl_pred, 4),
            "joblib_predict_s": round(t_joblib_pred, 4),
            "ms_per_row": round(t_joblib_pred / n * 1000, 3),
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"kesesuaian label    : {agree * 100:.4f}% ({n - label_mismatch:,}/{n:,})")
    print(f"selisih skor maks   : {max_delta:.3e}")
    print(f"latensi .joblib     : {report['timing']['ms_per_row']} ms/baris "
          f"({t_joblib_pred:.3f} s untuk {n:,} baris)")
    print(f"load                : pkl {t_pkl_load:.2f} s, joblib {t_joblib_load:.2f} s")
    print(f"laporan             : {OUT.relative_to(ROOT)}")

    if label_mismatch or max_delta > 1e-9:
        print("GAGAL: ekspor tidak setia kepada model asli", file=sys.stderr)
        return 1
    print("LULUS: ekspor identik dengan model asli")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
