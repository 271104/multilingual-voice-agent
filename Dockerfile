FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/models

WORKDIR /app

# Dependencies first: this layer is cached until requirements.txt changes.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY static ./static
COPY eval ./eval

# Run as a non-root user.
RUN useradd --create-home appuser && mkdir -p /models && chown -R appuser /app /models
USER appuser

EXPOSE 8000
# Mount a volume at /models so the Whisper download survives container restarts:
#   docker run -p 8000:8000 --env-file .env -v whisper-models:/models voice-agent
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
