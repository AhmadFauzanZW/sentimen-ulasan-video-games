"""Ekspor artifact model ke .joblib (Q6-A).

Menjalankan skrip ini di environment yang di-pin (requirements-export.txt,
scikit-learn==1.7.2) memastikan artifact yang dihasilkan berasal dari versi
library yang sama dengan yang membuat `sentiment_model_v1.pkl`, sehingga angka
macro-F1 0.9489 tetap menggambarkan objek yang sama.

Pakai:
    .venv-export/Scripts/python.exe scripts/export_joblib.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import joblib
import sklearn

ROOT = Path(__file__).resolve().parents[1]
SRC_PKL = ROOT / "models" / "sentiment_model_v1.pkl"
DST_JOBLIB = ROOT / "models" / "sentiment_model.joblib"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    if not SRC_PKL.exists():
        print(f"artifact sumber tidak ditemukan: {SRC_PKL}", file=sys.stderr)
        return 1

    artifact = joblib.load(SRC_PKL)
    if "pipeline" not in artifact or "threshold" not in artifact:
        print(f"{SRC_PKL.name} bukan bundel model yang dikenali", file=sys.stderr)
        return 1

    print(f"sklearn saat ekspor : {sklearn.__version__}")
    print(f"sklearn saat latih  : {artifact.get('sklearn_version')}")
    if sklearn.__version__ != artifact.get("sklearn_version"):
        print(
            "PERINGATAN: versi sklearn tidak sama dengan versi training; "
            "ekspor ini tidak membuktikan prediksi yang identik.",
            file=sys.stderr,
        )

    artifact["exported_with_sklearn"] = sklearn.__version__
    artifact["export_format"] = "joblib"
    joblib.dump(artifact, DST_JOBLIB, compress=3)

    manifest = {
        "source": SRC_PKL.name,
        "source_sha256": sha256(SRC_PKL),
        "output": DST_JOBLIB.name,
        "output_sha256": sha256(DST_JOBLIB),
        "source_bytes": SRC_PKL.stat().st_size,
        "output_bytes": DST_JOBLIB.stat().st_size,
        "sklearn_version": sklearn.__version__,
        "trained_sklearn_version": artifact.get("sklearn_version"),
        "model_version": artifact.get("version"),
        "trained_on": artifact.get("trained_on"),
        "validated_on": artifact.get("validated_on"),
        "validation_macro_f1": artifact.get("validation_macro_f1"),
        "threshold": artifact.get("threshold"),
        "labels": {str(k): v for k, v in (artifact.get("labels") or {}).items()},
    }
    manifest_path = ROOT / "reports" / "joblib_export.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"ditulis             : {DST_JOBLIB.relative_to(ROOT)} "
          f"({manifest['output_bytes']:,} byte, dari {manifest['source_bytes']:,} byte)")
    print(f"manifest            : {manifest_path.relative_to(ROOT)}")
    print("langkah berikutnya  : scripts/verify_joblib.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
