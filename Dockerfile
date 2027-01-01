# The default image runs offline checks with the Python standard library.
FROM python:3.12-slim AS base
ENV PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=20261222
WORKDIR /workspace/RootCellAI

# Build with --target tests for the optional CPU and split checks.
FROM base AS tests
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements-verification.txt .
RUN python -m pip install --no-cache-dir -r requirements-verification.txt
COPY . .
CMD ["python", "-B", "-m", "pytest", "tests", "-q", "-ra", "-p", "no:cacheprovider"]

FROM base AS verify
COPY . .
CMD ["python", "-B", "scripts/check_release.py"]
