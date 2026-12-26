# Recruiter demo image: DispatchDesk + legacy ERP + vendored VoxGraph/Mnemo.
FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080 \
    ERP_BASE_URL=http://127.0.0.1:8001 \
    VOXGRAPH_PATH=/app/vendor/voxgraph \
    PYTHONPATH=/app/vendor/mnemo:/app/vendor/voxgraph \
    LLM_PROVIDER=gemini \
    TTS_PROVIDER=deepgram \
    DEMO_MODE=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY vendor ./vendor
COPY core ./core
COPY legacy_erp ./legacy_erp
COPY evals ./evals
COPY docs ./docs
COPY start.sh BENCHMARKS.md README.md ./
RUN sed -i 's/\r$//' start.sh && chmod +x start.sh

EXPOSE 8080
CMD ["./start.sh"]
