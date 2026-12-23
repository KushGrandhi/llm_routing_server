# LLM Gateway - Production Docker Image
FROM python:3.11-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
# LiteLLM's bundled price map; no fetch from GitHub at import
ENV LITELLM_LOCAL_MODEL_COST_MAP=True

# Create non-root user for security
RUN groupadd --gid 1000 gateway && \
    useradd --uid 1000 --gid gateway --shell /bin/bash --create-home gateway

# Set working directory
WORKDIR /app

# Install dependencies first (better caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY --chown=gateway:gateway . .

# Create data directory for SQLite
RUN mkdir -p /app/data && chown gateway:gateway /app/data

# Switch to non-root user
USER gateway

# Expose port
EXPOSE 5000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:5000/health')" || exit 1

# Number of gunicorn workers; each one loads litellm, so keep it small on small hosts
ENV GUNICORN_WORKERS=2
# Worker timeout in seconds; long model responses need more than the default
ENV GUNICORN_TIMEOUT=120

# Run with gunicorn
CMD exec gunicorn run:flask_application \
    --bind 0.0.0.0:5000 \
    --workers ${GUNICORN_WORKERS} \
    --threads 2 \
    --timeout ${GUNICORN_TIMEOUT} \
    --access-logfile - \
    --error-logfile -

