# Dockerfile for Tomato ML Service

FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY tomato/requirements.txt ./tomato/requirements.txt
RUN pip install --no-cache-dir -r ./tomato/requirements.txt

COPY tomato ./tomato

WORKDIR /app/tomato

RUN mkdir -p /app/tomato/models /app/tomato/outputs /app/tomato/logs

EXPOSE 7000

HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7000/health', timeout=5)" || exit 1

CMD ["python", "server.py"]
