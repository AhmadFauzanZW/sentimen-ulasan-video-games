"""Instrumentasi MLflow Tracing untuk layanan sentimen.

Keputusan desain ada di docs/mlflow-tracing-design.md:
- Satu trace per permintaan: span ``predict`` (/predict) dan ``predict_batch``
  (/predict/batch).
- Semua panggilan MLflow fail-open: kegagalan pencatatan hanya warning di log,
  prediksi tidak pernah ikut gagal (D3).
- Aktif hanya bila ``MLFLOW_TRACKING_URI`` di-set (D5); tanpa itu span menjadi
  no-op dan layanan berjalan seperti sebelumnya.
"""
from __future__ import annotations

import logging
import os
import sys
import time
from contextlib import contextmanager
from typing import Any, Iterator, Mapping

logger = logging.getLogger(__name__)

DEFAULT_EXPERIMENT = "sentiment-predict"

# Jeda sebelum mencoba ulang set_experiment setelah gagal (mis. MLflow mati saat
# startup). Tanpa ini setiap request bisa menunggu HTTP timeout.
_EXPERIMENT_RETRY_SECONDS = 60.0


class _NoopSpan:
    """Pengganti span saat tracing nonaktif atau MLflow gagal dihubungi."""

    def set_inputs(self, value: Any) -> None:
        pass

    def set_outputs(self, value: Any) -> None:
        pass

    def set_attribute(self, name: str, value: Any) -> None:
        pass

    def set_attributes(self, attributes: Mapping[str, Any]) -> None:
        pass


class _GuardedSpan:
    """Membungkus span hidup supaya error MLflow tidak merembes ke handler."""

    def __init__(self, span: Any) -> None:
        self._span = span

    def _call(self, action: str, *args: Any) -> None:
        try:
            getattr(self._span, action)(*args)
        except Exception as exc:  # noqa: BLE001 - fail-open disengaja
            logger.warning("MLflow: %s pada span gagal (%s).", action, exc)

    def set_inputs(self, value: Any) -> None:
        self._call("set_inputs", value)

    def set_outputs(self, value: Any) -> None:
        self._call("set_outputs", value)

    def set_attribute(self, name: str, value: Any) -> None:
        self._call("set_attribute", name, value)

    def set_attributes(self, attributes: Mapping[str, Any]) -> None:
        for name, value in attributes.items():
            self._call("set_attribute", name, value)


class Tracker:
    """Pembungkus tipis MLflow tracing; satu instance per aplikasi."""

    def __init__(self) -> None:
        self._mlflow: Any = None
        self._experiment = ""
        self._experiment_ready = False
        self._last_experiment_attempt = 0.0
        self._uri = ""
        self._last_error = ""

        uri = os.environ.get("MLFLOW_TRACKING_URI", "").strip()
        if not uri:
            logger.info("MLflow tracing nonaktif: MLFLOW_TRACKING_URI tidak di-set.")
            return

        # Default MLflow: timeout 120 detik x 5 retry. Untuk fail-open, paksa
        # pendek sebelum mlflow diimpor supaya startup/permintaan tidak pernah
        # menggantung saat server sedang mati. Nilai di Dokploy tetap menang
        # karena memakai setdefault.
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "3")
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")

        try:
            import mlflow
        except Exception as exc:  # noqa: BLE001 - paket opsional
            logger.warning("MLflow tracing nonaktif: paket mlflow-tracing tidak tersedia (%s).", exc)
            return

        try:
            mlflow.set_tracking_uri(uri)
        except Exception as exc:  # noqa: BLE001
            logger.warning("MLflow tracing nonaktif: tracking URI ditolak (%s).", exc)
            return

        self._uri = uri
        self._mlflow = mlflow
        self._experiment = os.environ.get("MLFLOW_EXPERIMENT_NAME", "").strip() or DEFAULT_EXPERIMENT
        self._ensure_experiment()

    @property
    def enabled(self) -> bool:
        return self._mlflow is not None

    def status(self) -> dict[str, Any]:
        """Ringkasan untuk /health: apakah trace benar-benar terkirim."""
        return {
            "enabled": self.enabled,
            "tracking_uri": self._uri,
            "experiment": self._experiment,
            "experiment_ready": self._experiment_ready,
            "last_error": self._last_error,
        }

    def _ensure_experiment(self) -> None:
        """Pastikan experiment aktif; gagal tidak pernah menggagalkan request."""
        if self._mlflow is None or self._experiment_ready:
            return
        now = time.monotonic()
        if now - self._last_experiment_attempt < _EXPERIMENT_RETRY_SECONDS:
            return
        self._last_experiment_attempt = now
        try:
            self._mlflow.set_experiment(self._experiment)
            self._experiment_ready = True
            self._last_error = ""
        except Exception as exc:  # noqa: BLE001
            self._last_error = f"{type(exc).__name__}: {exc}"[:500]
            logger.warning(
                "MLflow: experiment '%s' belum bisa diakses (%s); trace dilewati sementara.",
                self._experiment, exc,
            )

    @contextmanager
    def span(self, name: str) -> Iterator[Any]:
        """Buka span bernama ``name``, atau no-op bila MLflow tidak siap."""
        if self._mlflow is None:
            yield _NoopSpan()
            return

        self._ensure_experiment()
        if not self._experiment_ready:
            yield _NoopSpan()
            return

        context = None
        try:
            context = self._mlflow.start_span(name=name)
            live = context.__enter__()
        except Exception as exc:  # noqa: BLE001
            self._last_error = f"span {name}: {type(exc).__name__}: {exc}"[:500]
            logger.warning("MLflow: span '%s' gagal dibuka (%s).", name, exc)
            yield _NoopSpan()
            return

        try:
            yield _GuardedSpan(live)
        except BaseException:
            try:
                context.__exit__(*sys.exc_info())
            except Exception as exc:  # noqa: BLE001
                logger.warning("MLflow: span '%s' gagal ditutup setelah error (%s).", name, exc)
            raise
        else:
            try:
                context.__exit__(None, None, None)
                self._last_error = ""
            except Exception as exc:  # noqa: BLE001
                self._last_error = f"span {name}: {type(exc).__name__}: {exc}"[:500]
                logger.warning("MLflow: span '%s' gagal dikirim (%s).", name, exc)
