
# API image. Library versions for the ML stack come from docker/pins.txt so they match the versions
# that created your saved models (pickled models must be loaded by the same scikit-learn version).
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY docker/pins.txt requirements-serving.txt ./
RUN pip install --no-cache-dir -r pins.txt -r requirements-serving.txt

COPY src ./src
COPY configs ./configs
COPY docs ./docs

RUN useradd --create-home appuser && mkdir -p /app/logs && chown -R appuser /app
USER appuser

EXPOSE 8000
CMD ["uvicorn", "--factory", "src.serving.app:create_app", "--host", "0.0.0.0", "--port", "8000"]
