# Live win-probability API
# Build:  docker build -t win-prob-api .
# Run:    docker run --rm -p 8000:8000 win-prob-api
#
# Needs models/logreg_params.json, made by:
#   python src/models/train_baselines.py && python src/models/export_logreg.py

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MODEL_PATH=/app/models/logreg_params.json

WORKDIR /app

# Dependencies first: this layer is cached until requirements-api.txt changes,
# so code edits rebuild in seconds.
COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

# Only the code the API imports, plus the exported model (a ~5 KB JSON file).
COPY src/__init__.py src/__init__.py
COPY src/api/ src/api/
COPY src/features/__init__.py src/features/state.py src/features/
COPY models/logreg_params.json models/logreg_params.json

# Never run a web service as root inside a container.
RUN useradd --create-home --uid 10001 appuser
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status == 200 else 1)"

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
