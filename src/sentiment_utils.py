"""Fungsi bantu untuk model sentimen ulasan Video Games (Kasus B).

Modul ini dipisah dari notebook supaya preprocessing yang dipakai saat training
sama persis dengan yang dipakai saat inference (misalnya nanti di FastAPI).
Pipeline yang disimpan ke .pkl mereferensikan fungsi di modul ini, sehingga
folder `src/` perlu ada di PYTHONPATH saat model dimuat ulang.
"""
import re

import numpy as np
import pandas as pd

# Judul bawaan Amazon ketika reviewer tidak menulis judul, misalnya "Five Stars".
# Judul seperti ini langsung membocorkan rating, jadi dikosongkan sebelum masuk model.
TEMPLATE_TITLE_RE = re.compile(r"^\s*(one|two|three|four|five)\s+stars?\s*$", re.IGNORECASE)
HTML_BREAK_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
MAX_CHARS = 3000  # sekitar persentil 99 panjang ulasan; sisanya jarang menambah informasi


def is_template_title(title) -> bool:
    return bool(TEMPLATE_TITLE_RE.match(str(title or "")))


def build_input(title, text, mask_template_title: bool = True) -> str:
    """Gabungkan judul dan teks ulasan menjadi satu string input model."""
    title = "" if title is None or (isinstance(title, float) and np.isnan(title)) else str(title)
    text = "" if text is None or (isinstance(text, float) and np.isnan(text)) else str(text)
    if mask_template_title and TEMPLATE_TITLE_RE.match(title):
        title = ""
    joined = f"{title.strip()} . {text.strip()}"
    joined = HTML_BREAK_RE.sub(" ", joined)
    return joined[:MAX_CHARS]


def build_input_frame(df: pd.DataFrame) -> list:
    """Dipakai sebagai langkah pertama Pipeline: DataFrame (title, text) -> list string."""
    return [build_input(t, x) for t, x in zip(df["title"], df["text"])]


def build_input_frame_keep_title(df: pd.DataFrame) -> list:
    """Varian pembanding: judul template tetap dipakai apa adanya."""
    return [build_input(t, x, mask_template_title=False) for t, x in zip(df["title"], df["text"])]
