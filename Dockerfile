# RootCellAI Reproducible CPU Verification & Synthetic Test Environment
#
# Note:
#   - CPU baselines (Centroid, L2 LogReg, LightGBM), synthetic unit tests
#     (tests/), and release verification (scripts/check_release.py) run on
#     standard x86_64 Linux/Windows CPU environments.
#   - GPU MLP training uses PyTorch with CUDA as locked in uv.lock.
#     See README.md and DATA.md for data acquisition and retraining details.

FROM python:3.12-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUTF8=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONHASHSEED=20261222 \
    SOURCE_DATE_EPOCH=1797998552 \
    OMP_NUM_THREADS=12 \
    MKL_NUM_THREADS=12 \
    OPENBLAS_NUM_THREADS=12 \
    NUMBA_NUM_THREADS=12 \
    NUMEXPR_NUM_THREADS=12 \
    OMP_DYNAMIC=FALSE \
    MKL_DYNAMIC=FALSE \
    MPLBACKEND=Agg

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        git \
        libgomp1 \
        make \
        poppler-utils \
    && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --no-cache-dir --upgrade pip && \
    python -m pip install --no-cache-dir \
        numpy \
        scipy \
        pandas \
        anndata \
        scanpy \
        scikit-misc \
        scikit-learn \
        lightgbm \
        matplotlib \
        pillow \
        pytest \
        psutil \
        pypdf \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        torch

WORKDIR /workspace/RootCellAI
COPY . /workspace/RootCellAI

CMD ["python", "-B", "scripts/check_release.py"]
