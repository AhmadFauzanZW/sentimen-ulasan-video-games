"""Layanan model sentimen: satu jalur prediksi untuk /predict dan /predict/batch.

Dua route berbagi `predict_frame` dan `response_for` di modul ini, supaya
preprocessing dan bentuk respons tidak bisa menyimpang satu sama lain
(risiko #2 pada docs/sentiment-api-design.md).
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
# Pipeline menyimpan referensi ke sentiment_utils.build_input, jadi src/ harus
# bisa diimpor sebelum artifact dimuat.
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

MODEL_NAME = "sentiment-tfidf-logreg"

# Daftar putih ?fields= — nama field adalah kontrak publik, jadi hanya yang ada
# di sini yang boleh diminta (D3 pada design doc).
ALLOWED_FIELDS: tuple[str, ...] = (
    "model_name",
    "model_version",
    "label",
    "score",
    "threshold",
    "status",
    "latency_ms",
)

KEY_COLUMNS = ("title", "text")


def as_str(value: Any) -> str:
    """Ubah satu sel tabel menjadi string, dengan NaN/None menjadi string kosong."""
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value)


def make_frame(texts: Sequence[str], titles: Sequence[str] | None = None) -> pd.DataFrame:
    """Bangun DataFrame (title, text) yang bentuknya sama dengan saat training."""
    text_list = [as_str(t) for t in texts]
    if titles is None:
        title_list = [""] * len(text_list)
    else:
        title_list = [as_str(t) for t in titles]
        if len(title_list) != len(text_list):
            raise ValueError("jumlah judul dan teks tidak sama")
    return pd.DataFrame({"title": title_list, "text": text_list})


@dataclass(frozen=True)
class Prediction:
    labels: list[str]
    scores: list[float]
    seconds: float
    ms_per_row: float = field(default=0.0)

    @classmethod
    def build(cls, labels: list[str], scores: list[float], seconds: float) -> "Prediction":
        per_row = (seconds / len(scores) * 1000) if scores else 0.0
        return cls(labels=labels, scores=scores, seconds=seconds, ms_per_row=per_row)


class SentimentService:
    """Pembungkus tipis di atas artifact .joblib."""

    def __init__(self, artifact_path: Path):
        bundle = joblib.load(artifact_path)
        self.pipeline = bundle["pipeline"]
        self.threshold = float(bundle["threshold"])
        self.label_map = {int(k): str(v) for k, v in bundle["labels"].items()}
        self.version = str(bundle.get("version", "unknown"))
        self.validation_macro_f1 = bundle.get("validation_macro_f1")
        self.trained_on = bundle.get("trained_on")
        self.validated_on = bundle.get("validated_on")
        self.artifact_path = Path(artifact_path)

    @property
    def name(self) -> str:
        return MODEL_NAME

    def predict_frame(self, frame: pd.DataFrame) -> Prediction:
        """Jalankan seluruh baris dalam satu panggilan predict_proba."""
        started = time.perf_counter()
        proba = self.pipeline.predict_proba(frame[list(KEY_COLUMNS)])[:, 1]
        seconds = time.perf_counter() - started

        raw = [float(p) for p in proba]
        labels = [self.label_map[1] if p >= self.threshold else self.label_map[0] for p in raw]
        scores = [round(p, 6) for p in raw]
        return Prediction.build(labels=labels, scores=scores, seconds=seconds)

    def response_for(
        self,
        label: str,
        score: float,
        latency_ms: float,
        fields: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model_name": MODEL_NAME,
            "model_version": self.version,
            "label": label,
            "score": score,
            "threshold": self.threshold,
            "status": "ok",
            "latency_ms": round(latency_ms, 3),
        }
        if not fields:
            return payload
        return {name: payload[name] for name in fields}
