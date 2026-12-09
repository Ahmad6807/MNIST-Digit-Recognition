FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GRADIO_SERVER_NAME=0.0.0.0

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Run `python scripts/export_model.py` before `docker build`.
COPY config.yaml .
COPY src ./src
COPY assets ./assets
COPY models/mnist_cnn.tflite ./models/mnist_cnn.tflite

EXPOSE 7860

CMD ["python", "src/app.py"]
