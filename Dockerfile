# Dockerfile for Symptoms Checker API (text and image models)

FROM python:3.12-slim

# Set working directory
WORKDIR /app

# Set environment variables (hosting platforms override PORT)
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PORT=8000

# Install Python dependencies first for better caching.
# CPU-only PyTorch is far smaller than the default GPU build.
COPY requirements.txt requirements-image.txt ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt -r requirements-image.txt

# Copy application code
COPY . .

# Retrain the text model inside the container: a model.joblib saved on Windows
# cannot be loaded on Linux, and this also matches the installed library versions
RUN python train_model.py

# Export the retrained text model for the offline (on-phone) page
RUN python export_offline.py --text

# Create non-root user for security
RUN adduser --disabled-password --gecos '' appuser && \
    chown -R appuser:appuser /app
USER appuser

# Expose port
EXPOSE 8000

# Health check (python instead of curl, which the slim image doesn't include)
HEALTHCHECK --interval=30s --timeout=30s --start-period=60s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://localhost:{os.environ[\"PORT\"]}/health')" || exit 1

# Run the application (one worker: each worker loads its own copy of the models)
CMD ["sh", "-c", "exec uvicorn api:app --host 0.0.0.0 --port ${PORT}"]
