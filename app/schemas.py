"""Skema request/response untuk layanan sentimen."""
from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field, field_validator

MAX_TEXT_CHARS = 20_000
MAX_BATCH_ROWS = 5_000


class PredictRequest(BaseModel):
    """Satu ulasan. `text` wajib, `title` opsional (D2)."""

    text: Annotated[str, Field(min_length=1, max_length=MAX_TEXT_CHARS,
                               description="Isi ulasan. Wajib.",
                               examples=["This game is an absolute masterpiece, 10/10."])]
    title: Annotated[str | None, Field(default=None, max_length=500,
                                      description="Judul ulasan. Opsional; judul template seperti "
                                                  "'Five Stars' akan dikosongkan otomatis.",
                                      examples=["One of the best games I've played"])]

    @field_validator("text")
    @classmethod
    def text_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text tidak boleh hanya berisi spasi")
        return value

    model_config = {
        "json_schema_extra": {
            "examples": [{"text": "This game is an absolute masterpiece, 10/10.",
                          "title": "One of the best games I've played"}]
        }
    }


class PredictResponse(BaseModel):
    """Respons default (skema penuh). `?fields=` memangkasnya (D3)."""

    model_name: str = Field(description="Nama model yang melayani permintaan.")
    model_version: str = Field(description="Versi artifact .joblib.")
    label: Literal["positif", "negatif"]
    score: float = Field(description="P(positif) dari predict_proba, skala 0..1.")
    threshold: float = Field(description="Ambang keputusan yang dipakai model.")
    status: str = Field(default="ok")
    latency_ms: float | None = Field(default=None, description="Waktu inferensi.")


class BatchSummary(BaseModel):
    rows: int
    positif: int
    negatif: int
    mean_score: float
    text_column: str
    title_column: str | None = None
    truncated: bool = False
    # Baris yang tidak memuat satu kata pun dari kosakata model (mis. teks
    # Indonesia). Labelnya berasal dari base rate, bukan dari isi ulasan.
    unknown: int = 0


class BatchPreviewRow(BaseModel):
    row: int
    title: str | None = None
    text: str
    label: Literal["positif", "negatif"]
    score: float
    threshold: float


class BatchPreviewResponse(BaseModel):
    status: str = "ok"
    model_name: str
    model_version: str
    summary: BatchSummary
    preview: list[BatchPreviewRow]
    preview_limit: int
    columns: list[str]
    latency_ms: float


class ColumnsResponse(BaseModel):
    """Dipakai UI untuk menampilkan dropdown pemilih kolom (Q11-B)."""

    columns: list[str]
    suggested_text: str | None = None
    suggested_title: str | None = None
    rows: int
    format: str


class ErrorResponse(BaseModel):
    detail: str
