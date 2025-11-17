FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Install system deps + tesseract
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    libtesseract-dev \
    gcc \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY p2.py ./p2.py

# Copy all model files into a consistent location inside image
COPY best_model*.pkl /app/models/

EXPOSE 8000

# Environment defaults (override per-service in compose if needed)
ENV MODEL_PATH=/app/models/best_model.pkl \
    OCR_LANG=eng \
    SAVE_OCR_JSON=true \
    OCR_JSON_DIR=/app/_ocr_json_api \
    HISTORY_DIR=/app/_history \
    TESSERACT_CMD=/usr/bin/tesseract

RUN mkdir -p /app/_ocr_json_api /app/_history

CMD ["uvicorn", "p2:app", "--host", "0.0.0.0", "--port", "8000"]