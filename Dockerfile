# SentinelGuard Production Container
FROM python:3.11-slim

# Prevent Python from writing .pyc files and force unbuffered stdout/stderr
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/app/.matplotlib

WORKDIR /app

# Install minimal OS dependencies for compilation and healthchecks
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code, models, data, and assets
COPY src/ ./src/
COPY models/ ./models/
COPY data/ ./data/
COPY assets/ ./assets/
COPY api.py app.py ./

# Create matplotlib cache directory with write permissions
RUN mkdir -p /app/.matplotlib && chmod -R 777 /app/.matplotlib

# Expose FastAPI (8000) and Streamlit (8501)
EXPOSE 8000 8501

# Default command runs FastAPI microservice
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
