# Layanan sentimen — image runtime untuk VPS 2 GB.
# scikit-learn 1.7.2 di-pin karena artifact diekspor dari versi itu (D4).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app:/app/src \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Dependensi lebih dulu supaya layer ini di-cache saat kode berubah.
COPY requirements-deploy.txt ./
RUN pip install --no-cache-dir -r requirements-deploy.txt

# Hanya yang dibutuhkan runtime: kode aplikasi, preprocessing, artifact, halaman.
COPY src/ ./src/
COPY app/ ./app/
COPY scripts/ ./scripts/
COPY models/sentiment_model.joblib ./models/
COPY reports/joblib_verification.json ./reports/

# Berjalan sebagai pengguna biasa, bukan root.
RUN useradd --create-home --uid 10001 appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request,sys; \
sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status==200 else 1)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
