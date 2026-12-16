"""API sentimen ulasan video games.

Tiga route yang dinilai tugas (D1, D3, D5):
    POST /predict          satu ulasan, `?fields=` memangkas respons
    POST /predict/batch    berkas CSV/Excel, `?format=json|csv`
    POST /batch/columns    kolom terdeteksi, untuk dropdown pemilih kolom

Semua route /predict* wajib header `x-api-key` (D6).
"""
from __future__ import annotations

import io
import os
import time
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.fileio import FileError, LoadedFile, frame_for_columns, read_upload, suggest_columns
from app.model_service import ALLOWED_FIELDS, SentimentService, make_frame
from app.schemas import (
    MAX_BATCH_ROWS,
    BatchPreviewResponse,
    BatchPreviewRow,
    BatchSummary,
    ColumnsResponse,
    PredictRequest,
    PredictResponse,
)
from app.tracking import Tracker

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "sentiment_model.joblib"
STATIC_DIR = ROOT / "app" / "static"
PREVIEW_LIMIT = 50
PREVIEW_CHARS = 220
# Jumlah baris contoh yang dibawa ke trace batch (D1 di docs/mlflow-tracing-design.md).
TRACE_SAMPLE_ROWS = 10
TRACE_OUTPUT_FIELDS = (
    "model_name",
    "model_version",
    "label",
    "score",
    "threshold",
    "latency_ms",
    "status",
    "warning",
)

API_KEY = os.environ.get("SENTIMENT_API_KEY", "kelas-mlops-2026")
API_KEY_HEADER = "x-api-key"

# Apakah halaman demo boleh menerima kunci dari server dan mengisinya otomatis.
# Berguna untuk demo kelas; matikan ("0") di server publik supaya kunci tidak
# dibagikan ke siapa pun yang membuka halaman.
SHOW_KEY_HINT = os.environ.get("SENTIMENT_UI_KEY_HINT", "1").strip() not in {"0", "false", "no"}


def create_app(model_path: Path | None = None) -> FastAPI:
    app = FastAPI(
        title="API Sentimen Ulasan Video Games",
        version="1.0.0",
        description=(
            "Model TF-IDF + Logistic Regression (Kasus B). "
            "`text` wajib, `title` opsional. Semua endpoint prediksi memerlukan "
            "header `x-api-key`."
        ),
    )

    artifact = Path(model_path or os.environ.get("SENTIMENT_MODEL_PATH", DEFAULT_MODEL))
    # Dimuat eager saat startup: 5 detik load habis sebelum pengguna pertama
    # membuka halaman, sehingga UI tidak perlu state cold start (Q11-D).
    service = SentimentService(artifact)
    app.state.service = service
    tracker = Tracker()
    app.state.tracker = tracker

    # ---------------------------------------------------------------- auth
    def require_key(x_api_key: Annotated[str | None, Header(alias=API_KEY_HEADER)] = None) -> None:
        if not x_api_key:
            raise HTTPException(
                status_code=401,
                detail=f"Header {API_KEY_HEADER} wajib diisi.",
                headers={"WWW-Authenticate": API_KEY_HEADER},
            )
        if x_api_key != API_KEY:
            raise HTTPException(
                status_code=401,
                detail=f"{API_KEY_HEADER} tidak dikenali.",
                headers={"WWW-Authenticate": API_KEY_HEADER},
            )

    Guarded = Annotated[None, Depends(require_key)]

    def parse_fields(raw: str | None) -> list[str] | None:
        """Validasi `?fields=` terhadap daftar putih (D3)."""
        if not raw:
            return None
        requested = [part.strip() for part in raw.split(",") if part.strip()]
        if not requested:
            return None
        unknown = [name for name in requested if name not in ALLOWED_FIELDS]
        if unknown:
            raise HTTPException(
                status_code=422,
                detail=(f"field tidak dikenal: {', '.join(unknown)}. "
                        f"Pilihan: {', '.join(ALLOWED_FIELDS)}."),
            )
        return requested

    # -------------------------------------------------------------- health
    @app.get("/health", tags=["meta"], summary="Status layanan")
    def health() -> dict:
        return {
            "status": "ok",
            "model_name": service.name,
            "model_version": service.version,
            "threshold": service.threshold,
            "validation_macro_f1": service.validation_macro_f1,
            "artifact": service.artifact_path.name,
            "tracing": app.state.tracker.status(),
        }

    @app.get("/ui/config", tags=["meta"], summary="Konfigurasi untuk halaman demo")
    def ui_config() -> dict:
        # Kunci hanya dikirim bila SENTIMENT_UI_KEY_HINT aktif (default, untuk
        # demo kelas). Di server publik set variabel itu ke 0 agar halaman
        # tidak membagikan kunci kepada siapa pun yang membukanya.
        return {
            "api_key": API_KEY if SHOW_KEY_HINT else None,
            "api_key_header": API_KEY_HEADER,
            "fields": list(ALLOWED_FIELDS),
            "max_batch_rows": MAX_BATCH_ROWS,
            "model_name": service.name,
            "model_version": service.version,
            "threshold": service.threshold,
            "validation_macro_f1": service.validation_macro_f1,
            "trained_on": service.trained_on,
            "validated_on": service.validated_on,
        }

    # ------------------------------------------------------------- predict
    @app.post(
        "/predict",
        response_model=PredictResponse,
        response_model_exclude_none=True,
        tags=["predict"],
        summary="Prediksi satu ulasan",
        dependencies=[Depends(require_key)],
    )
    def predict(
        payload: PredictRequest,
        fields: Annotated[str | None, Query(
            description="Pilih field respons, mis. `label,score`. Kosongkan untuk skema penuh."
        )] = None,
    ) -> JSONResponse:
        wanted = parse_fields(fields)

        started = time.perf_counter()
        with tracker.span("predict") as span:
            span.set_inputs({"text": payload.text, "title": payload.title or ""})
            prediction = service.predict_frame(make_frame([payload.text], [payload.title or ""]))
            latency_ms = (time.perf_counter() - started) * 1000

            full_body = service.response_for(
                prediction.labels[0],
                prediction.scores[0],
                latency_ms,
                None,
                unknown=prediction.unknown[0],
            )
            body = {name: full_body[name] for name in wanted if name in full_body} if wanted else full_body

            span.set_outputs({name: full_body[name] for name in TRACE_OUTPUT_FIELDS if name in full_body})
            span.set_attributes(
                {
                    "endpoint": "/predict",
                    "model_name": service.name,
                    "model_version": service.version,
                    "threshold": service.threshold,
                    "latency_ms": round(latency_ms, 3),
                    "unknown": prediction.unknown[0],
                    "requested_fields": ",".join(wanted) if wanted else "full",
                    "status": "ok",
                }
            )
        return JSONResponse(content=body)

    # --------------------------------------------------------------- batch
    async def _load(file: UploadFile) -> LoadedFile:
        payload = await file.read()
        try:
            return read_upload(file.filename or "", payload, MAX_BATCH_ROWS)
        except FileError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post(
        "/batch/columns",
        response_model=ColumnsResponse,
        tags=["batch"],
        summary="Kolom terdeteksi pada berkas (untuk pemilih kolom)",
        dependencies=[Depends(require_key)],
    )
    async def batch_columns(file: Annotated[UploadFile, File(description="CSV atau Excel")]) -> ColumnsResponse:
        loaded = await _load(file)
        text_col, title_col = suggest_columns(loaded.frame)
        return ColumnsResponse(
            columns=loaded.columns,
            suggested_text=text_col,
            suggested_title=title_col,
            rows=loaded.total_rows,
            format=loaded.format,
        )

    @app.post(
        "/predict/batch",
        tags=["batch"],
        summary="Prediksi banyak ulasan dari CSV/Excel",
        dependencies=[Depends(require_key)],
        responses={
            200: {"description": "JSON pratinjau (format=json) atau berkas CSV (format=csv)"},
            422: {"model": None, "description": "Berkas tidak bisa dibaca atau melebihi batas baris"},
        },
    )
    async def predict_batch(
        file: Annotated[UploadFile, File(description="CSV atau Excel, maksimum 5.000 baris diproses")],
        fmt: Annotated[Literal["json", "csv"], Query(alias="format",
                                                    description="json = pratinjau, csv = unduhan")] = "json",
        text_column: Annotated[str | None, Query(description="Timpa kolom teks yang terdeteksi")] = None,
        title_column: Annotated[str | None, Query(description="Timpa kolom judul; kosongkan untuk tanpa judul")] = None,
    ):
        loaded = await _load(file)

        chosen_text = text_column or loaded.text_column
        chosen_title = title_column if title_column is not None else loaded.title_column
        if chosen_title == "":
            chosen_title = None
        if chosen_text is None or chosen_text not in loaded.columns:
            raise HTTPException(
                status_code=422,
                detail=f"Kolom teks '{chosen_text}' tidak ada. Pilihan: {', '.join(loaded.columns[:12])}.",
            )

        frame = frame_for_columns(loaded, chosen_text, chosen_title)
        with tracker.span("predict_batch") as span:
            span.set_inputs(
                {
                    "filename": file.filename or "",
                    "format": fmt,
                    "text_column": chosen_text,
                    "title_column": chosen_title,
                    "rows": len(frame),
                    "truncated": loaded.truncated,
                    "sample": [
                        {
                            "row": index + 1,
                            "title": _snippet(frame.iloc[index]["title"]),
                            "text": _snippet(frame.iloc[index]["text"]),
                        }
                        for index in range(min(TRACE_SAMPLE_ROWS, len(frame)))
                    ],
                }
            )

            started = time.perf_counter()
            prediction = service.predict_frame(frame)
            elapsed_ms = (time.perf_counter() - started) * 1000

            shown = min(PREVIEW_LIMIT, len(prediction.labels))
            preview: list[BatchPreviewRow] = []
            for index in range(shown):
                title_value = frame.iloc[index]["title"]
                title_text = "" if title_value is None else str(title_value).strip()
                label_value: Literal["positif", "negatif"] = (
                    "positif" if prediction.labels[index] == "positif" else "negatif"
                )
                preview.append(
                    BatchPreviewRow(
                        row=index + 1,
                        title=title_text or None,
                        text=_snippet(frame.iloc[index]["text"]),
                        label=label_value,
                        score=prediction.scores[index],
                        threshold=service.threshold,
                    )
                )
            positif = sum(1 for label in prediction.labels if label == "positif")
            summary = BatchSummary(
                rows=len(prediction.labels),
                positif=positif,
                negatif=len(prediction.labels) - positif,
                mean_score=round(sum(prediction.scores) / len(prediction.scores), 6),
                text_column=chosen_text,
                title_column=chosen_title,
                truncated=loaded.truncated,
                unknown=sum(1 for flag in prediction.unknown if flag),
            )

            # Trace batch: ringkasan + maksimal 10 baris contoh (D1, D2).
            span.set_outputs(
                {
                    "summary": summary.model_dump(),
                    "sample": [row.model_dump() for row in preview[:TRACE_SAMPLE_ROWS]],
                }
            )
            span.set_attributes(
                {
                    "endpoint": "/predict/batch",
                    "model_name": service.name,
                    "model_version": service.version,
                    "threshold": service.threshold,
                    "latency_ms": round(elapsed_ms, 3),
                    "rows": len(prediction.labels),
                    "format": fmt,
                    "status": "ok",
                }
            )

            if fmt == "csv":
                annotated = loaded.frame.copy()
                annotated["label"] = prediction.labels
                annotated["score"] = prediction.scores
                annotated["threshold"] = service.threshold
                annotated["unknown"] = prediction.unknown
                buffer = io.StringIO()
                annotated.to_csv(buffer, index=False)
                filename = _annotated_name(file.filename or "prediksi.csv")
                return StreamingResponse(
                    iter([buffer.getvalue()]),
                    media_type="text/csv; charset=utf-8",
                    headers={
                        "Content-Disposition": f'attachment; filename="{filename}"',
                        "X-Rows-Predicted": str(len(prediction.labels)),
                    },
                )

            return BatchPreviewResponse(
                model_name=service.name,
                model_version=service.version,
                summary=summary,
                preview=preview,
                preview_limit=PREVIEW_LIMIT,
                columns=loaded.columns,
                latency_ms=round(elapsed_ms, 3),
            )

    # ---------------------------------------------------------------- page
    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index(request: Request) -> HTMLResponse:
        page = STATIC_DIR / "index.html"
        if not page.exists():
            return HTMLResponse("<h1>Halaman demo belum dibangun.</h1>", status_code=500)
        return HTMLResponse(page.read_text(encoding="utf-8"))

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    return app


def _snippet(value: object, limit: int = PREVIEW_CHARS) -> str:
    text = "" if value is None else str(value)
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _annotated_name(filename: str) -> str:
    stem = Path(filename).stem or "prediksi"
    return f"{stem}_prediksi.csv"


app = create_app()
