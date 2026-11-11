FROM node:22-bookworm-slim AS frontend
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false FORWARDED_ALLOW_IPS=*
WORKDIR /app
COPY requirements*.txt ./
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements-export.txt
COPY easy_classifiers/ ./easy_classifiers/
COPY examples/ ./examples/
COPY data/processed/ ./data/processed/
COPY artifacts/credit-debit/modernbert/ ./artifacts/credit-debit/modernbert/
COPY artifacts/fish-images/ ./artifacts/fish-images/
COPY artifacts/fish-text/ ./artifacts/fish-text/
COPY --from=frontend /app/frontend/dist ./frontend/dist
RUN useradd --create-home --uid 10001 classifier \
    && mkdir -p /data/workspace /data/cache \
    && chown -R classifier:classifier /data /app/artifacts
USER classifier
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=3)"
CMD ["python", "-m", "easy_classifiers", "serve", "--host", "0.0.0.0", "--workspace", "/data/workspace", "--cache-dir", "/data/cache"]
