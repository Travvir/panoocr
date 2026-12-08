FROM nvidia/cuda:12.8.0-base-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# System deps for OpenCV / Pillow / projection
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-venv \
    python3-dev \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    curl \
    git \
    wget \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

RUN pip3 install --break-system-packages uv

RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" \
    # Prefer torch's bundled CUDA/NCCL libs over paddle's older pins.
    LD_LIBRARY_PATH="/opt/venv/lib/python3.12/site-packages/torch/lib:${LD_LIBRARY_PATH}"

ENV TORCH_CUDA_ARCH_LIST="8.0;8.6;8.7;8.9;9.0;10.0;12.0+PTX" \
    CUDA_CACHE_PATH=/weights/panoocr/.nv/ComputeCache \
    CUDA_CACHE_MAXSIZE=2147483648

WORKDIR /app

# Dependency install is keyed only on requirements.txt. Application source
# is copied after this, so a one-line code change does not reinstall torch
# or Paddle.
COPY requirements.txt ./

# Torch (cu128) + app deps, then Blackwell paddle-gpu (cu129).
# paddlepaddle-gpu pins an older nvidia-nccl that breaks `import torch`
# (undefined symbol: ncclDevCommCreate). Reinstall torch last so its NCCL wins;
# single-GPU PaddleOCR still works with the newer NCCL.
# requirements.txt already includes the florence2, paddleocr, and rapidocr
# extra packages, so the local tree is not installed in this layer.
RUN UV_CONCURRENT_DOWNLOADS=4 uv pip install --no-cache \
    --extra-index-url https://download.pytorch.org/whl/cu128 \
    -r requirements.txt \
 && uv pip uninstall -y paddlepaddle || true \
 && uv pip install --no-cache paddlepaddle-gpu==3.3.0 \
    -i https://www.paddlepaddle.org.cn/packages/stable/cu129/ \
 && UV_CONCURRENT_DOWNLOADS=4 uv pip install --no-cache --force-reinstall \
    --extra-index-url https://download.pytorch.org/whl/cu128 \
    torch torchvision

# Models are not copied into this image. The worker downloads them onto the
# mounted /weights volume on first boot and reuses that directory after.
# Import panoocr from the copied tree instead of reinstalling it.
ENV PYTHONPATH=/app/src \
    API_URL=http://localhost:5000 \
    TASK_BASE_DIR=/tasks \
    POLL_INTERVAL=2 \
    API_RETRY_INTERVAL=5 \
    IDLE_UNLOAD_POLLS=5 \
    HF_HOME=/weights/panoocr \
    HF_HUB_CACHE=/weights/panoocr/hub \
    HF_MODULES_CACHE=/weights/panoocr/modules \
    PADDLE_PDX_CACHE_HOME=/weights/panoocr/paddleocr \
    TRITON_CACHE_DIR=/weights/panoocr/.triton \
    XDG_CACHE_HOME=/weights/panoocr/.cache \
    PANOCR_FLORENCE_DIR=/weights/panoocr/florence2-large \
    PANOCR_PADDLE_DIR=/weights/panoocr/paddleocr \
    PANOCR_RAPID_DIR=/weights/panoocr/rapidocr \
    PANOCR_E2P=gpu \
    HOT_LOAD=false \
    RESIDUE_UNLOAD=false \
    VESSEL_IP=10.10.0.2 \
    ACQUIRE_GPU_TRIES=5 \
    ACQUIRE_GPU_INTERVAL=10 \
    CUDA_PROCESS_RESTARTS=2 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True \
    PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT=0 \
    PANOCR_PADDLE_DEVICE=gpu:0

HEALTHCHECK --interval=60s --timeout=30s --start-period=60s --retries=3 \
    CMD nvidia-smi || exit 1

RUN cp /opt/venv/bin/python /opt/venv/bin/panoocr

# Least-changed files first, so a worker.py edit does not recopy src.
COPY scripts ./scripts
COPY src ./src
COPY worker.py .

CMD ["panoocr", "worker.py"]
