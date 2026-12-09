#!/usr/bin/env bash
# Build travvir/ojo:panooocr-test and run in-container smoke checks.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE_TAG="${IMAGE_TAG:-travvir/ojo:panooocr-test}"
WEIGHTS_DIR="${WEIGHTS_DIR:-/weights/panoocr}"
LOAD_ENGINES="${LOAD_ENGINES:-0}"

cd "$ROOT"

echo "=== Building ${IMAGE_TAG} from ${ROOT} ==="
docker build -t "${IMAGE_TAG}" .

GPU_ARGS=()
PANOCR_E2P_EFFECTIVE="${PANOCR_E2P:-gpu}"

add_device_gpu_args() {
  # Fallback when nvidia-container-toolkit / --gpus is not configured.
  # Mount host driver devices + driver userspace libs so torch/nvidia-smi work.
  GPU_ARGS+=(
    --device=/dev/nvidia0
    --device=/dev/nvidiactl
    --device=/dev/nvidia-uvm
    --device=/dev/nvidia-uvm-tools
    -v /usr/bin/nvidia-smi:/usr/bin/nvidia-smi:ro
  )
  local libdir=/usr/lib/x86_64-linux-gnu
  for lib in \
    libcuda.so.1 \
    libnvidia-ml.so.1 \
    libnvidia-ptxjitcompiler.so.1 \
    libnvidia-nvvm.so.4 \
    libnvidia-gpucomp.so.595.99.02
  do
    if [[ -e "${libdir}/${lib}" ]]; then
      GPU_ARGS+=(-v "${libdir}/${lib}:${libdir}/${lib}:ro")
    fi
  done
  # Also mount versioned sonames if present (resolved by the .so.1 links above usually)
  while IFS= read -r path; do
    GPU_ARGS+=(-v "${path}:${path}:ro")
  done < <(ls -1 "${libdir}"/libcuda.so.* "${libdir}"/libnvidia-ml.so.* 2>/dev/null | grep -v '\.1$' || true)
  echo "=== Using host device-mount GPU fallback (no nvidia docker runtime) ==="
}

if [[ "${FORCE_CPU:-0}" == "1" ]]; then
  echo "=== FORCE_CPU=1: running without GPU ==="
  PANOCR_E2P_EFFECTIVE=cpu
elif [[ "${FORCE_GPUS:-0}" == "1" ]] || docker info 2>/dev/null | grep -qi 'Runtimes:.*nvidia'; then
  if docker run --rm --gpus all nvidia/cuda:12.8.0-base-ubuntu24.04 nvidia-smi >/dev/null 2>&1; then
    GPU_ARGS+=(--gpus all)
    echo "=== NVIDIA docker runtime OK: enabling --gpus all ==="
  else
    echo "=== --gpus all failed; falling back to device mounts ==="
    add_device_gpu_args
  fi
elif [[ -e /dev/nvidia0 ]] && command -v nvidia-smi >/dev/null 2>&1; then
  add_device_gpu_args
else
  echo "=== No host NVIDIA devices; CPU smoke only ==="
  PANOCR_E2P_EFFECTIVE=cpu
fi

MOUNT_ARGS=()
if [[ -d "${WEIGHTS_DIR}" ]]; then
  MOUNT_ARGS+=(-v "${WEIGHTS_DIR}:/weights/panoocr:ro")
  echo "=== Mounting weights ${WEIGHTS_DIR} -> /weights/panoocr ==="
else
  echo "=== Weights dir ${WEIGHTS_DIR} missing; engine load will soft-skip unless LOAD_ENGINES=1 ==="
fi

REQUIRE_CUDA=0
if [[ "${#GPU_ARGS[@]}" -gt 0 && "${PANOCR_E2P_EFFECTIVE}" == "gpu" ]]; then
  REQUIRE_CUDA=1
fi

echo "=== Running container smoke check (PANOCR_E2P=${PANOCR_E2P_EFFECTIVE} REQUIRE_CUDA=${REQUIRE_CUDA}) ==="
docker run --rm \
  "${GPU_ARGS[@]}" \
  "${MOUNT_ARGS[@]}" \
  -e PANOCR_E2P="${PANOCR_E2P_EFFECTIVE}" \
  -e LOAD_ENGINES="${LOAD_ENGINES}" \
  -e REQUIRE_CUDA="${REQUIRE_CUDA}" \
  -e IMAGE_TAG="${IMAGE_TAG}" \
  -e TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}" \
  "${IMAGE_TAG}" \
  panoocr /app/scripts/container_smoke_check.py
