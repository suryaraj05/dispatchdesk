# Slim image for Cloud Run. Public /healthz and /evals need no API keys.
# Live voice still needs VoxGraph on VOXGRAPH_PATH and a reachable ERP (ERP_BASE_URL).
FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY vendor/mnemo /opt/mnemo
ENV PYTHONPATH=/opt/mnemo

COPY core ./core
COPY legacy_erp ./legacy_erp
COPY evals ./evals
COPY docs ./docs
COPY BENCHMARKS.md README.md ./

EXPOSE 8080
# Cloud Run sets PORT. Bind all interfaces.
CMD ["sh", "-c", "uvicorn core.server:app --host 0.0.0.0 --port ${PORT:-8080}"]
