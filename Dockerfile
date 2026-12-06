FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# LightGBM requires OpenMP (libgomp1) at runtime; include make for Makefile entrypoints
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 make \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml README.md Makefile ./
COPY src ./src
COPY tests ./tests
COPY sample_inputs ./sample_inputs
COPY data ./data

CMD ["python", "-m", "src.main", "--data-dir", "data", "--output", "artifacts/benchmark_report.json"]
