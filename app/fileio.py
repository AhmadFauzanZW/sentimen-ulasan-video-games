"""Membaca berkas CSV/Excel untuk route batch.

Satu tempat untuk deteksi format, deteksi kolom teks, dan batas baris, supaya
UI (route /batch/columns) dan prediksi memakai logika yang sama.
"""
from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB; batas nyata di VPS 2 GB
TEXT_CANDIDATES = (
    "text", "reviewtext", "review_text", "ulasan", "komentar", "isi", "content",
    "review", "reviewbody", "body", "teks", "message", "comment", "review_text_",
)
TITLE_CANDIDATES = ("title", "judul", "summary", "headline", "reviewtitle", "review_title")
EXCEL_SUFFIXES = (".xlsx", ".xlsm", ".xls")
CSV_SUFFIXES = (".csv", ".tsv", ".txt")

_NORMALISE_RE = re.compile(r"[^a-z0-9]")
# Nama kolom yang hampir pasti bukan judul ulasan: ID, nama pengguna, tanggal.
NOT_TITLE_NAMES = (
    "id", "userid", "reviewerid", "asin", "parentasin", "skuid", "orderid",
    "timestamp", "date", "time", "verifiedpurchase", "helpful", "rating", "overall",
)


class FileError(Exception):
    """Kesalahan yang aman ditampilkan ke pengguna."""


@dataclass
class LoadedFile:
    frame: pd.DataFrame
    columns: list[str]
    format: str
    text_column: str
    title_column: str | None
    total_rows: int

    @property
    def truncated(self) -> bool:
        return len(self.frame) < self.total_rows


def normalise(name: str) -> str:
    return _NORMALISE_RE.sub("", str(name).lower())


def _pick(columns: list[str], candidates: tuple[str, ...], exclude: str | None = None) -> str | None:
    by_norm = {normalise(c): c for c in columns if c != exclude}
    for candidate in candidates:
        if candidate in by_norm:
            return by_norm[candidate]
    return None


def _looks_like_text(series: pd.Series) -> bool:
    """Kolom yang isinya panjang dan unik — kandidat kuat untuk teks ulasan."""
    if series.empty:
        return False
    sample = series.dropna().astype(str).head(200)
    if sample.empty:
        return False
    avg_len = sample.str.len().mean()
    return bool(avg_len >= 25 and sample.nunique() > max(5, len(sample) * 0.5))


def _title_candidate(frame: pd.DataFrame, column: str) -> bool:
    """Judul ulasan itu pendek, berisi kata, dan bukan ID atau stempel waktu."""
    if normalise(column) in NOT_TITLE_NAMES:
        return False
    if pd.api.types.is_numeric_dtype(frame[column]) or pd.api.types.is_datetime64_any_dtype(frame[column]):
        return False

    sample = frame[column].dropna().astype(str).head(200)
    if sample.empty:
        return False

    avg_len = sample.str.len().mean()
    if not (3 <= avg_len <= 120):
        return False

    # ID dan hash: token tunggal yang mengandung angka, atau token sangat panjang.
    # Judul satu kata ("Amazing", "Broken") harus tetap lolos — yang membedakan
    # keduanya adalah angka dan panjang, bukan ada tidaknya spasi.
    single_token = (sample.str.split().str.len() < 1.6)
    has_digit = sample.str.contains(r"\d")
    very_long = sample.str.len() > 16
    looks_like_id = (single_token & (has_digit | very_long))
    if looks_like_id.mean() > 0.6:
        return False

    # Judul asli hampir selalu punya huruf kapital di awal.
    if sample.str.match(r"^[a-z]").mean() > 0.8:
        return False

    return True


def suggest_columns(frame: pd.DataFrame) -> tuple[str | None, str | None]:
    """Tebak kolom teks dan judul; None berarti pengguna harus memilih sendiri."""
    columns = [str(c) for c in frame.columns]
    text_col = _pick(columns, TEXT_CANDIDATES)
    title_col = _pick(columns, TITLE_CANDIDATES, exclude=text_col)

    if title_col is not None and not _title_candidate(frame, title_col):
        title_col = None

    if text_col is None:
        # Tebakan terakhir: kolom string terpanjang yang bukan kolom judul.
        scored = []
        for column in columns:
            if column == title_col:
                continue
            series = frame[column]
            if series.dtype == object or pd.api.types.is_string_dtype(series):
                if _looks_like_text(series):
                    scored.append((series.astype(str).str.len().mean(), column))
        if scored:
            text_col = max(scored)[1]

    if title_col is None and text_col is not None:
        candidates = []
        for column in columns:
            if column == text_col:
                continue
            if _title_candidate(frame, column):
                sample = frame[column].dropna().astype(str).head(200)
                candidates.append((sample.str.len().mean(), column))
        if candidates:
            # Kolom terpendek yang lolos biasanya judul, bukan paragraf kedua.
            title_col = min(candidates)[1]

    return text_col, title_col


def read_upload(filename: str, payload: bytes, max_rows: int) -> LoadedFile:
    """Baca CSV/Excel dari bytes unggahan dan pilih kolom teksnya."""
    if not payload:
        raise FileError("Berkas kosong.")
    if len(payload) > MAX_UPLOAD_BYTES:
        raise FileError(
            f"Ukuran berkas {len(payload) / 1024 / 1024:.1f} MB melebihi batas "
            f"{MAX_UPLOAD_BYTES / 1024 / 1024:.0f} MB."
        )

    suffix = Path(filename or "").suffix.lower()
    buffer = io.BytesIO(payload)

    try:
        if suffix in EXCEL_SUFFIXES:
            frame = pd.read_excel(buffer, sheet_name=0)
            fmt = "excel"
        elif suffix == ".tsv":
            frame = _read_csv(buffer, sep="\t")
            fmt = "tsv"
        elif suffix in CSV_SUFFIXES:
            frame = _read_csv(buffer, sep=None)
            fmt = "csv"
        else:
            raise FileError(
                f"Format '{suffix or 'tanpa ekstensi'}' belum didukung. "
                "Pakai .csv, .tsv, .xlsx, atau .xls."
            )
    except FileError:
        raise
    except Exception as exc:  # pandas melempar banyak tipe berbeda
        raise FileError(f"Berkas tidak bisa dibaca: {exc}") from exc

    if frame.empty:
        raise FileError("Berkas tidak berisi baris data.")

    frame.columns = [str(c) for c in frame.columns]
    total_rows = len(frame)
    text_col, title_col = suggest_columns(frame)

    if text_col is None:
        raise FileError(
            "Tidak ada kolom teks yang bisa dikenali. "
            f"Kolom yang ada: {', '.join(frame.columns[:12])}."
        )

    # Batas keras dengan angka nyata, tanpa pemotongan diam-diam (Q11-C):
    # berkas 41.2k baris bukan 5.000 baris pertama, dan pengguna harus tahu itu.
    if total_rows > max_rows:
        raise FileError(
            f"Berkas berisi {total_rows:,} baris, batas layanan ini {max_rows:,}. "
            "Pecah berkasnya lalu unggah ulang."
        )

    return LoadedFile(
        frame=frame,
        columns=[str(c) for c in frame.columns],
        format=fmt,
        text_column=text_col,
        title_column=title_col,
        total_rows=total_rows,
    )


COMMON_DELIMITERS = (",", ";", "\t", "|")


def _guess_delimiter(raw: bytes, encoding: str) -> str:
    """Tebak pemisah dari baris judul saja.

    csv.Sniffer() melihat seluruh berkas dan bisa menebak '.' sebagai pemisah
    ketika satu-satunya kolom berisi kalimat bertanda baca (kolom jadi 'wT',
    'xt', dst). Karena itu pemisah dipilih dengan dua aturan yang bisa
    dipertanggungjawabkan: jumlah kolom harus > 1, dan jumlah itu harus
    konsisten di baris-baris awal.
    """
    text = raw.decode(encoding, errors="strict")
    lines = [line for line in text.splitlines() if line.strip()][:20]
    if not lines:
        return ","

    def field_count(line: str, sep: str) -> int:
        return len(next(csv.reader([line], delimiter=sep)))

    best, best_cols = ",", 1
    for sep in COMMON_DELIMITERS:
        try:
            counts = [field_count(line, sep) for line in lines]
        except csv.Error:
            continue
        if counts[0] <= 1:
            continue
        # Pemisah yang benar memberi jumlah kolom sama di hampir semua baris.
        dominant = max(set(counts), key=counts.count)
        if counts.count(dominant) / len(counts) >= 0.8 and dominant > best_cols:
            best, best_cols = sep, dominant
    return best


def _read_csv(buffer: io.BytesIO, sep: str | None) -> pd.DataFrame:
    """CSV dengan encoding yang tidak selalu UTF-8 (berkas Excel Indonesia sering cp1252)."""
    raw = buffer.getvalue()
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            if sep is not None:
                return pd.read_csv(io.BytesIO(raw), sep=sep, engine="python",
                                   encoding=encoding)
            guessed = _guess_delimiter(raw, encoding)
            frame = pd.read_csv(io.BytesIO(raw), sep=guessed, engine="python",
                                encoding=encoding)
            # Satu kolom berarti berkas memang satu kolom, bukan salah tebak:
            # pemisah ',' adalah pilihan aman untuk kasus itu.
            return frame
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
        except pd.errors.ParserError as exc:
            last_error = exc
            continue
    raise FileError("CSV tidak bisa dibaca; periksa pemisah kolom dan encoding-nya.") from last_error


def frame_for_columns(loaded: LoadedFile, text_column: str, title_column: str | None) -> pd.DataFrame:
    """Ambil dua kolom yang dipilih pengguna dan beri nama title/text."""
    if text_column not in loaded.frame.columns:
        raise FileError(f"Kolom '{text_column}' tidak ada di berkas.")
    if title_column and title_column not in loaded.frame.columns:
        raise FileError(f"Kolom '{title_column}' tidak ada di berkas.")
    out = pd.DataFrame({"text": loaded.frame[text_column]})
    out["title"] = loaded.frame[title_column] if title_column else ""
    return out[["title", "text"]]
