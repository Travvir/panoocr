"""
PanoOCR Inference Worker
Hot-loads model once and processes tasks from Flask backend queue.
Supports graceful shutdown with configurable timeout.
"""

import os
import sys
import gc
import json
import time
import shutil
import threading
import uuid
import subprocess
import signal
import logging
import requests
import torch
from typing import Optional, Dict, Any

from panoocr.pipeline import TieredRecognizer, resolve_bands


# ==================== Configuration ====================
API_URL = os.getenv("API_URL", "http://localhost:5000")
MODEL_NAME = "panoocr"
TASK_BASE_DIR = os.getenv("TASK_BASE_DIR", "/tasks")
POLL_INTERVAL = int(os.getenv("POLL_INTERVAL", "2"))

HEARTBEAT_INTERVAL = int(os.getenv("HEARTBEAT_INTERVAL", "5"))
HOT_LOAD = os.getenv("HOT_LOAD", "false").lower() == "true"
WORKER_ID = str(uuid.uuid4())
API_RETRY_INTERVAL = int(os.getenv("API_RETRY_INTERVAL", "5"))
IDLE_UNLOAD_POLLS = int(os.getenv("IDLE_UNLOAD_POLLS", "5"))
RESIDUE_UNLOAD = os.getenv("RESIDUE_UNLOAD", "false").lower() == "true"
ACQUIRE_GPU_TRIES = max(1, int(os.getenv("ACQUIRE_GPU_TRIES", "5")))
ACQUIRE_GPU_INTERVAL = max(1, int(os.getenv("ACQUIRE_GPU_INTERVAL", "10")))
CUDA_PROCESS_RESTARTS = max(1, int(os.getenv("CUDA_PROCESS_RESTARTS", "2")))

VESSEL_IP = os.getenv("VESSEL_IP", "10.10.0.2")
PANOCR_FLORENCE_DIR = os.getenv(
    "PANOCR_FLORENCE_DIR", "/weights/panoocr/florence2-large"
)
PANOCR_PADDLE_DIR = os.getenv("PANOCR_PADDLE_DIR", "/weights/panoocr/paddleocr")
PANOCR_RAPID_DIR = os.getenv("PANOCR_RAPID_DIR", "/weights/panoocr/rapidocr")
PANOCR_E2P = os.getenv("PANOCR_E2P", "gpu")
FLORENCE2_MODEL_ID = os.getenv("FLORENCE2_MODEL_ID", "microsoft/Florence-2-large")

def get_public_ip() -> str:
    return VESSEL_IP

def get_system_info() -> Dict[str, Any]:
    """Inspect local hardware specs (CPU cores, RAM in MB, Swap in MB, VRAM in MB, GPU model)."""
    info = {
        "cpu": os.cpu_count() or 0,
        "ram": 0,
        "swap": 0,
        "vram": 0,
        "gpu": "N/A"
    }
    try:
        with open("/proc/meminfo", "r") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    info["ram"] = int(line.split()[1]) // 1024
                elif line.startswith("SwapTotal:"):
                    info["swap"] = int(line.split()[1]) // 1024
    except Exception:
        pass
    try:
        raw = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,nounits,noheader"],
            encoding="utf-8"
        ).strip().splitlines()[0].split(", ")
        info["gpu"] = raw[0].strip()
        info["vram"] = int(raw[1].strip())
    except Exception:
        pass
    return info

# ==================== Logging Setup ====================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# ==================== Global State ====================
shutdown_requested = False

worker_status = "idle"
current_task_id = None
pano = None  # TieredRecognizer instance (name kept for unload paths)


# ==================== Signal Handlers ====================
def signal_handler(signum, frame):
    """Handle shutdown signals gracefully."""
    global shutdown_requested
    signal_name = "SIGTERM" if signum == signal.SIGTERM else "SIGINT"
    logger.info(f"Received {signal_name}, initiating graceful shutdown...")
    shutdown_requested = True


def register_signal_handlers():
    """Register handlers for graceful shutdown."""
    signal.signal(signal.SIGTERM, signal_handler)
    signal.signal(signal.SIGINT, signal_handler)


# ==================== API Helper Functions ====================
def retry_api_call(method: str, url: str, **kwargs) -> Optional[requests.Response]:
    """
    Retry API call indefinitely with static interval.
    Logs every 10th consecutive failure to prevent log spam.
    """
    retry_count = 0
    while not shutdown_requested:
        try:
            response = requests.request(method, url, timeout=30, **kwargs)

            if retry_count > 0:
                logger.info(f"API call succeeded after {retry_count} retries")

            return response

        except Exception as e:
            retry_count += 1

            if retry_count % 10 == 0:
                logger.warning(
                    f"API call failed {retry_count} times: {method} {url} - {e}"
                )

            time.sleep(API_RETRY_INTERVAL)

    logger.info("Shutdown requested, aborting API call")
    return None


def claim_task() -> Optional[Dict[str, Any]]:
    """
    Claim the next task from the queue.

    Returns:
        Task dict with task_id, input_files, parameters or None if queue empty
    """
    url = f"{API_URL}/task/{MODEL_NAME}"
    response = retry_api_call("GET", url)

    if response is None:
        return None

    if response.status_code == 204:
        return None

    if response.status_code == 200:
        return response.json()

    logger.error(f"Unexpected claim response: {response.status_code} - {response.text}")
    return None


def update_task_status(
    task_id: str,
    status: Optional[str] = None,
    progress: Optional[int] = None,
    error_message: Optional[str] = None,
) -> bool:
    """
    Update task status via API.

    Returns:
        True if successful, False otherwise
    """
    url = f"{API_URL}/status/{MODEL_NAME}/{task_id}"
    payload = {}

    if status:
        payload["status"] = status
    if progress is not None:
        payload["progress"] = progress
    if error_message:
        payload["error_message"] = error_message

    response = retry_api_call("POST", url, json=payload)
    return response is not None and response.status_code == 200


# ==================== CUDA & Model Management ====================
def patch_transformers_for_florence2():
    """
    Florence-2's remote modeling_florence2.py statically includes 'from flash_attn import ...'
    inside an `if is_flash_attn_2_available():` block. Transformers' dynamic module loader
    parses this via regex in get_imports() and check_imports(), raising an ImportError
    if flash_attn is not installed in the environment, even though Florence-2 natively
    supports and falls back to PyTorch's built-in SDPA (which runs natively on Blackwell).

    This patch strips 'flash_attn' from the dynamic module import check so Florence-2
    loads seamlessly using native SDPA on Blackwell and other GPUs.
    """
    try:
        import transformers.dynamic_module_utils as dynamic_module_utils

        if hasattr(dynamic_module_utils, "get_imports"):
            orig_get_imports = dynamic_module_utils.get_imports

            def patched_get_imports(filename):
                imports = orig_get_imports(filename)
                return [imp for imp in imports if imp != "flash_attn"]

            dynamic_module_utils.get_imports = patched_get_imports

        if hasattr(dynamic_module_utils, "check_imports"):
            orig_check_imports = dynamic_module_utils.check_imports

            def patched_check_imports(filename):
                try:
                    return orig_check_imports(filename)
                except ImportError as e:
                    if "flash_attn" in str(e):
                        return []
                    raise

            dynamic_module_utils.check_imports = patched_check_imports

        try:
            import transformers.utils.import_utils as import_utils
            if hasattr(import_utils, "is_flash_attn_2_available"):
                import_utils.is_flash_attn_2_available = lambda: False
        except Exception:
            pass

        logger.info("Configured transformers dynamic module loader to use native SDPA (bypassed flash_attn check)")
    except Exception as e:
        logger.warning(f"Could not patch transformers dynamic module utils: {e}")


def _prepare_persistent_caches() -> None:
    """Keep first-run downloads and CUDA/Triton JIT on the weights volume."""
    cache_dirs = [
        os.environ.get("HF_HOME", "/weights/panoocr"),
        os.environ.get("HF_HUB_CACHE", "/weights/panoocr/hub"),
        os.environ.get("HF_MODULES_CACHE", "/weights/panoocr/modules"),
        os.environ.get("PADDLE_PDX_CACHE_HOME", "/weights/panoocr/paddleocr"),
        os.environ.get("TRITON_CACHE_DIR", "/weights/panoocr/.triton"),
        os.environ.get("XDG_CACHE_HOME", "/weights/panoocr/.cache"),
        os.environ.get("CUDA_CACHE_PATH", "/weights/panoocr/.nv/ComputeCache"),
    ]
    for path in cache_dirs:
        try:
            os.makedirs(path, exist_ok=True)
        except OSError as exc:
            logger.warning("Could not create cache dir %s: %s", path, exc)
    logger.info(
        "Persistent caches: hf=%s paddle=%s cuda=%s triton=%s",
        os.environ.get("HF_HOME"),
        os.environ.get("PADDLE_PDX_CACHE_HOME"),
        os.environ.get("CUDA_CACHE_PATH"),
        os.environ.get("TRITON_CACHE_DIR"),
    )


def _ensure_volume_weights() -> None:
    """Download missing models onto the mounted /weights volume. Later boots reuse them."""
    _ensure_florence_on_volume()
    _ensure_rapid_on_volume()
    os.environ["PADDLE_PDX_CACHE_HOME"] = PANOCR_PADDLE_DIR
    os.makedirs(PANOCR_PADDLE_DIR, exist_ok=True)
    official = os.path.join(PANOCR_PADDLE_DIR, "official_models", "PP-OCRv4_mobile_det")
    if os.path.isdir(official) or os.path.isdir(os.path.join(PANOCR_PADDLE_DIR, "det")):
        logger.info("Paddle weights on volume: %s", PANOCR_PADDLE_DIR)
    else:
        logger.info(
            "Paddle weights missing; first engine load downloads into %s",
            PANOCR_PADDLE_DIR,
        )


def _ensure_florence_on_volume() -> None:
    marker = os.path.join(PANOCR_FLORENCE_DIR, "config.json")
    if os.path.isfile(marker):
        logger.info("Florence weights on volume: %s", PANOCR_FLORENCE_DIR)
        return
    os.makedirs(PANOCR_FLORENCE_DIR, exist_ok=True)
    logger.info("Downloading Florence-2-large onto %s", PANOCR_FLORENCE_DIR)
    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ["TRANSFORMERS_OFFLINE"] = "0"
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(repo_id=FLORENCE2_MODEL_ID, local_dir=PANOCR_FLORENCE_DIR)
        logger.info("Florence download finished: %s", PANOCR_FLORENCE_DIR)
    except Exception as exc:
        logger.warning("Florence volume download failed: %s", exc)


def _ensure_rapid_on_volume() -> None:
    """Point Rapid's model dir at the volume so a download survives the container."""
    os.makedirs(PANOCR_RAPID_DIR, exist_ok=True)
    try:
        import rapidocr

        pkg_models = os.path.join(os.path.dirname(rapidocr.__file__), "models")
    except Exception as exc:
        logger.warning("RapidOCR package not importable: %s", exc)
        return

    if os.path.islink(pkg_models):
        pass
    elif os.path.isdir(pkg_models):
        for name in os.listdir(pkg_models):
            src = os.path.join(pkg_models, name)
            dst = os.path.join(PANOCR_RAPID_DIR, name)
            if os.path.isfile(src) and not os.path.exists(dst):
                shutil.copy2(src, dst)
        shutil.rmtree(pkg_models)
        os.symlink(PANOCR_RAPID_DIR, pkg_models)
    else:
        os.makedirs(os.path.dirname(pkg_models), exist_ok=True)
        os.symlink(PANOCR_RAPID_DIR, pkg_models)

    has_onnx = any(name.endswith(".onnx") for name in os.listdir(PANOCR_RAPID_DIR))
    if has_onnx:
        logger.info("RapidOCR weights on volume: %s", PANOCR_RAPID_DIR)
        return
    logger.info("Downloading RapidOCR models onto %s", PANOCR_RAPID_DIR)
    logging.getLogger("RapidOCR").setLevel(logging.ERROR)
    try:
        from rapidocr import RapidOCR

        RapidOCR()
    except Exception as exc:
        logger.warning("RapidOCR volume download failed: %s", exc)
        return
    logger.info("RapidOCR download finished: %s", PANOCR_RAPID_DIR)


def init_cuda_environment():
    """Configure PyTorch and CUDA optimizations for Blackwell (sm_120) and log diagnostics."""
    # Ensure transformers dynamic module loader is patched before any model loading
    patch_transformers_for_florence2()

    try:
        import torch
        if torch.cuda.is_available():
            device_count = torch.cuda.device_count()
            for d in range(device_count):
                device_name = torch.cuda.get_device_name(d)
                cap = torch.cuda.get_device_capability(d)
                logger.info(f"CUDA Device {d}: {device_name} (Capability: sm_{cap[0]}{cap[1]})")

            arch_list = torch.cuda.get_arch_list()
            logger.info(f"PyTorch CUDA Arch List: {' '.join(arch_list)}")

            # Check if running on Blackwell (compute capability >= 12)
            cap = torch.cuda.get_device_capability(0)
            if cap[0] >= 12:
                logger.info("Detected NVIDIA Blackwell architecture (sm_120+)")

            # Enable Tensor Core acceleration for Blackwell and modern architectures
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            # benchmark=True autotunes every new crop shape and looks like a
            # long compile on the first task. Crop sizes are fixed per band.
            torch.backends.cudnn.benchmark = False
            logger.info("Enabled TF32; cuDNN benchmark autotune disabled")
        else:
            logger.warning("CUDA is not available, worker will run on CPU")
    except ImportError:
        logger.warning("PyTorch not installed or not found during CUDA initialization")
    except Exception as e:
        logger.warning(f"Failed to configure CUDA environment: {e}")


def is_cuda_oom(exc: BaseException) -> bool:
    """Check if exception is a CUDA out of memory error."""
    oom_type = getattr(torch.cuda, "OutOfMemoryError", None)
    generic_oom = getattr(torch, "OutOfMemoryError", None)
    if isinstance(oom_type, type) and isinstance(exc, oom_type):
        return True
    if isinstance(generic_oom, type) and isinstance(exc, generic_oom):
        return True
    message = str(exc).lower()
    if "out of memory" in message and ("cuda" in message or "gpu" in message or "alloc" in message):
        return True
    return False


def is_cuda_driver_oom(exc: BaseException) -> bool:
    """True for sticky CUDA driver OOMs (async 'CUDA error: out of memory')."""
    msg = str(exc).lower()
    return "cuda error:" in msg and "out of memory" in msg


def _rss_mb() -> Optional[float]:
    """Current process RSS in MiB from /proc (Linux containers)."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024.0, 1)
    except Exception:
        return None
    return None


def _nvidia_smi_used_mb() -> Optional[float]:
    """Device memory used as reported by nvidia-smi (includes non-torch allocators)."""
    try:
        raw = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,nounits,noheader",
            ],
            encoding="utf-8",
            timeout=5,
        ).strip().splitlines()[0]
        return float(raw.strip())
    except Exception:
        return None


def _resource_snapshot() -> Dict[str, Any]:
    snap: Dict[str, Any] = {
        "rss_mb": _rss_mb(),
        "smi_used_mb": _nvidia_smi_used_mb(),
        "cuda_alloc_mb": None,
        "cuda_reserved_mb": None,
        "cuda_peak_alloc_mb": None,
        "cuda_peak_reserved_mb": None,
    }
    try:
        if torch.cuda.is_available():
            snap["cuda_alloc_mb"] = round(torch.cuda.memory_allocated() / (1024 ** 2), 1)
            snap["cuda_reserved_mb"] = round(torch.cuda.memory_reserved() / (1024 ** 2), 1)
            snap["cuda_peak_alloc_mb"] = round(
                torch.cuda.max_memory_allocated() / (1024 ** 2), 1
            )
            snap["cuda_peak_reserved_mb"] = round(
                torch.cuda.max_memory_reserved() / (1024 ** 2), 1
            )
    except Exception:
        pass
    return snap


def _log_resources(prefix: str, level: int = logging.INFO, **extra: Any) -> None:
    """Emit a single-line timing/memory snapshot for docker log watching."""
    fields = {**_resource_snapshot(), **extra}
    parts = [f"{key}={value}" for key, value in fields.items() if value is not None]
    logger.log(level, "%s %s", prefix, " ".join(parts))


def _log_cuda_memory(prefix: str) -> None:
    """Backward-compatible alias used on OOM paths."""
    _log_resources(prefix, level=logging.WARNING)


def release_cuda_memory() -> None:
    """Best-effort free of cached CUDA blocks. Cannot reset a poisoned driver context."""
    gc.collect()
    if not torch.cuda.is_available():
        return
    try:
        torch.cuda.synchronize()
    except Exception:
        logger.warning("CUDA synchronize failed while releasing memory", exc_info=True)
    try:
        torch.cuda.empty_cache()
    except Exception:
        logger.warning("CUDA empty_cache failed", exc_info=True)
    try:
        torch.cuda.ipc_collect()
    except Exception:
        pass
    gc.collect()


def restart_worker_process(task: Optional[Dict[str, Any]], reason: str) -> None:
    """
    Replace this process so the NVIDIA driver drops the CUDA context.

    In-process unload/empty_cache cannot recover from a poisoned CUDA context,
    which is why a container restart appears to "fix" panoocr. execv has the same
    effect without depending on Docker restart policy, and can retry the
    in-flight task.
    """
    restart_count = int(os.environ.get("VESSEL_CUDA_RESTARTS", "0"))
    if restart_count >= CUDA_PROCESS_RESTARTS:
        return

    if task is not None:
        os.environ["VESSEL_RETRY_TASK"] = json.dumps(task)
    os.environ["VESSEL_CUDA_RESTARTS"] = str(restart_count + 1)

    logger.warning(
        f"Re-execing worker to reset CUDA context ({reason}); "
        f"restart {restart_count + 1}/{CUDA_PROCESS_RESTARTS}"
    )
    sys.stdout.flush()
    sys.stderr.flush()
    os.execv(sys.executable, [sys.executable, *sys.argv])


def unload_model() -> None:
    """Unload model from GPU memory to free all VRAM when idle or after OOM."""
    global pano
    if pano is not None:
        logger.info("Unloading TieredRecognizer engines to free all GPU VRAM")
        try:
            if hasattr(pano, "unload"):
                pano.unload()
        except Exception as e:
            logger.warning(f"Error while releasing tiered recognizer: {e}")
        del pano
        pano = None

    release_cuda_memory()
    _log_resources("worker_unload_done")


def interruptible_sleep(duration: float) -> None:
    """Sleep for duration, waking up early if shutdown is requested."""
    deadline = time.monotonic() + duration
    while not shutdown_requested and time.monotonic() < deadline:
        time.sleep(min(0.5, deadline - time.monotonic()))


def validate_and_load_model():
    """Instantiate TieredRecognizer (Florence + Paddle + Rapid) globally."""
    global pano

    patch_transformers_for_florence2()
    os.environ.setdefault("PANOCR_E2P", PANOCR_E2P)

    logger.info(
        "Loading TieredRecognizer (florence=%s paddle=%s rapid=%s e2p=%s)",
        PANOCR_FLORENCE_DIR,
        PANOCR_PADDLE_DIR,
        PANOCR_RAPID_DIR,
        PANOCR_E2P,
    )
    _log_resources("worker_load_start")
    if torch.cuda.is_available():
        try:
            torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass
    start_time = time.perf_counter()

    pano = TieredRecognizer(
        florence_dir=PANOCR_FLORENCE_DIR,
        paddle_dir=PANOCR_PADDLE_DIR,
        rapid_dir=PANOCR_RAPID_DIR,
    )
    pano.load()

    load_time = time.perf_counter() - start_time
    _log_resources("worker_load_done", load_s=round(load_time, 2))

    try:
        from PIL import Image

        logger.info("Warming up Florence engine on GPU...")
        warmup_start = time.perf_counter()
        dummy_img = Image.new("RGB", (64, 64), color="white")
        florence = pano._engines.get("FLORENCE_2")
        if florence is not None:
            florence.recognize(dummy_img)
        _log_resources(
            "worker_warmup_done",
            warmup_s=round(time.perf_counter() - warmup_start, 2),
        )
    except Exception as e:
        if is_cuda_oom(e):
            raise
        logger.warning(f"Model warm-up skipped: {e}")

    _log_resources("worker_ready")
    logger.info("Worker is ready to process tasks")


# ==================== Task Processing ====================


def _fail_task(
    task_id: str, error_message: str, exc: Optional[BaseException] = None
) -> bool:
    logger.error(f"Task {task_id} failed: {error_message}", exc_info=exc)
    update_task_status(task_id, status="failed", error_message=error_message)
    return False


def _run_task(task: Dict[str, Any]) -> bool:
    global pano
    task_id = task["task_id"]
    input_files = task.get("input_files", [])
    params = task.get("parameters", {})

    logger.info(f"Processing task {task_id}")
    logger.info(f"  Input files: {input_files}")
    logger.info(f"  Parameters: {params}")

    if pano is None:
        validate_and_load_model()

    # Validate input files
    if not input_files or len(input_files) == 0:
        raise ValueError("No input files provided")

    # Build paths
    input_dir = os.path.join(TASK_BASE_DIR, MODEL_NAME, task_id, "input")
    output_dir = os.path.join(TASK_BASE_DIR, MODEL_NAME, task_id, "output")

    os.makedirs(input_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    # Validate input image
    source_image_path = input_files[0]
    if not os.path.exists(source_image_path):
        raise FileNotFoundError(f"Input image not found: {source_image_path}")
    if not os.path.isfile(source_image_path):
        raise ValueError(f"Input path is not a file: {source_image_path}")

    update_task_status(task_id, progress=10)

    bands = resolve_bands(params)
    logger.info(f"Active bands: {bands}")

    update_task_status(task_id, progress=20)

    # Run inference with torch.inference_mode and suppress empty_cache thrashing across crops
    logger.info(f"Running tiered PanoOCR inference on {source_image_path}")
    try:
        from PIL import Image as _PILImage

        with _PILImage.open(source_image_path) as _im:
            pano_w, pano_h = _im.size
    except Exception:
        pano_w, pano_h = None, None

    if torch.cuda.is_available():
        try:
            torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass
    _log_resources(
        "worker_task_infer_start",
        task_id=task_id,
        bands=",".join(bands),
        pano_w=pano_w,
        pano_h=pano_h,
    )
    task_t0 = time.perf_counter()
    inf_start = time.perf_counter()

    orig_empty_cache = torch.cuda.empty_cache if hasattr(torch.cuda, "empty_cache") else None
    if orig_empty_cache:
        torch.cuda.empty_cache = lambda: None

    try:
        with torch.inference_mode():
            result = pano.recognize(source_image_path, bands=bands, params=params)
    finally:
        if orig_empty_cache:
            torch.cuda.empty_cache = orig_empty_cache
        release_cuda_memory()

    inf_duration = time.perf_counter() - inf_start
    num_detections = len(result.results) if hasattr(result, "results") else 0
    _log_resources(
        "worker_task_infer_done",
        task_id=task_id,
        infer_s=round(inf_duration, 2),
        detections=num_detections,
        bands=",".join(bands),
    )

    update_task_status(task_id, progress=90)

    # Save output
    output_path = os.path.join(output_dir, "panoocr_results.json")
    save_t0 = time.perf_counter()
    result.save_json(output_path)
    if pano_w and pano_h:
        from panoocr.ocr.debug_mask import DEBUG_MASK_FILENAME, write_confidence_mask

        debug_path = os.path.join(output_dir, DEBUG_MASK_FILENAME)
        write_confidence_mask((pano_w, pano_h), result.results, debug_path)
        logger.info(f"Wrote OCR debug mask: {debug_path}")
    _log_resources(
        "worker_task_done",
        task_id=task_id,
        save_s=round(time.perf_counter() - save_t0, 2),
        total_s=round(time.perf_counter() - task_t0, 2),
        detections=num_detections,
        output=output_path,
    )

    update_task_status(task_id, status="completed", progress=100)
    logger.info(f"Task {task_id} completed successfully")

    return True


def process_task(task: Dict[str, Any]) -> bool:
    task_id = task["task_id"]
    last_oom: Optional[BaseException] = None

    for attempt in range(1, ACQUIRE_GPU_TRIES + 1):
        if shutdown_requested:
            break
        try:
            return _run_task(task)
        except Exception as exc:
            if not is_cuda_oom(exc):
                return _fail_task(task_id, str(exc), exc)

            last_oom = exc
            logger.warning(
                f"Task {task_id} encountered CUDA OOM on attempt {attempt}/{ACQUIRE_GPU_TRIES}: {exc}"
            )
            _log_cuda_memory(f"Task {task_id} OOM")
            unload_model()

            # Driver-level OOM poisons this process's CUDA context. Further
            # in-process load/retry loops will keep failing until the process
            # dies (the same recovery as restarting the container).
            if is_cuda_driver_oom(exc) and not shutdown_requested:
                restart_worker_process(task, reason=f"driver OOM on {task_id}")

            if attempt >= ACQUIRE_GPU_TRIES or shutdown_requested:
                break

            logger.warning(
                f"Task {task_id} CUDA OOM (attempt {attempt}/{ACQUIRE_GPU_TRIES}). "
                f"Retrying in {ACQUIRE_GPU_INTERVAL}s..."
            )
            interruptible_sleep(ACQUIRE_GPU_INTERVAL)

    return _fail_task(
        task_id,
        f"Task {task_id} failed after {ACQUIRE_GPU_TRIES} CUDA OOM attempt(s): {last_oom}",
        last_oom,
    )


# ==================== Heartbeat ====================
def heartbeat_loop():
    while not shutdown_requested:
        try:
            url = f"{API_URL}/heartbeat/{MODEL_NAME}/{WORKER_ID}"
            payload = {
                "status": worker_status,
                "task_id": current_task_id,
                "public_ip": get_public_ip(),
                "model_name": MODEL_NAME,
                "system": get_system_info(),
                "worker_id": WORKER_ID,
            }
            requests.post(url, json=payload, timeout=5)
        except Exception:
            pass
        time.sleep(HEARTBEAT_INTERVAL)


# ==================== Main Worker Loop ====================
def main():
    global pano, worker_status, current_task_id

    logger.info("=" * 60)
    logger.info("PanoOCR Inference Worker Starting")
    logger.info("=" * 60)
    logger.info(f"Worker ID:           {WORKER_ID}")
    logger.info(f"API URL:             {API_URL}")
    logger.info(f"Model Name:          {MODEL_NAME}")
    logger.info(f"Florence dir:        {PANOCR_FLORENCE_DIR}")
    logger.info(f"Paddle dir:          {PANOCR_PADDLE_DIR}")
    logger.info(f"Rapid dir:           {PANOCR_RAPID_DIR}")
    logger.info(f"E2P backend:         {PANOCR_E2P}")
    logger.info(f"Florence-2 Model ID: {FLORENCE2_MODEL_ID}")
    logger.info(f"Task Base Dir:       {TASK_BASE_DIR}")
    logger.info(
        f"Poll Interval:       {POLL_INTERVAL}s (retry: {API_RETRY_INTERVAL}s, heartbeat: {HEARTBEAT_INTERVAL}s)"
    )
    logger.info(f"Idle Unload Polls:   {IDLE_UNLOAD_POLLS} (HOT_LOAD={HOT_LOAD})")
    logger.info(f"Acquire GPU Tries:   {ACQUIRE_GPU_TRIES} (interval: {ACQUIRE_GPU_INTERVAL}s)")
    logger.info(f"Residue Unload:      {RESIDUE_UNLOAD}")
    logger.info(f"CUDA process restarts: {CUDA_PROCESS_RESTARTS}")
    logger.info("=" * 60)

    _prepare_persistent_caches()
    _ensure_volume_weights()
    register_signal_handlers()
    init_cuda_environment()

    threading.Thread(target=heartbeat_loop, daemon=True).start()

    if HOT_LOAD:
        try:
            validate_and_load_model()
        except Exception as e:
            if is_cuda_oom(e):
                logger.warning(
                    f"CUDA OOM during startup hot-load ({e}); will load on first task"
                )
                unload_model()
            else:
                logger.error(f"Failed to load model: {e}", exc_info=True)
                sys.exit(1)

    logger.info("Entering main processing loop...")

    pending_retry = os.environ.pop("VESSEL_RETRY_TASK", None)
    idle_polls = 0
    while not shutdown_requested:
        try:
            worker_status = "idle"
            current_task_id = None

            if pending_retry:
                task = json.loads(pending_retry)
                pending_retry = None
                logger.info(f"Retrying in-flight task after CUDA reset: {task.get('task_id')}")
            else:
                task = claim_task()

            if task is None:
                if not shutdown_requested:
                    if not HOT_LOAD and pano is not None:
                        idle_polls += 1
                        if idle_polls >= IDLE_UNLOAD_POLLS:
                            logger.info(
                                f"Idle for {idle_polls} poll(s), unloading PanoOCR model to free all GPU VRAM"
                            )
                            unload_model()
                            idle_polls = 0
                            if RESIDUE_UNLOAD:
                                logger.info("RESIDUE_UNLOAD is enabled: exiting worker to release CUDA context")
                                sys.exit(0)
                    else:
                        idle_polls = 0
                    time.sleep(POLL_INTERVAL)
                continue

            # Task received — reset idle poll counter
            idle_polls = 0
            worker_status = "running"
            current_task_id = task["task_id"]
            succeeded = process_task(task)
            if succeeded:
                os.environ.pop("VESSEL_CUDA_RESTARTS", None)
            worker_status = "idle"
            current_task_id = None
            idle_polls = 0

        except Exception as e:
            logger.error(f"Unexpected error in main loop: {e}", exc_info=True)
            idle_polls = 0
            time.sleep(POLL_INTERVAL)

    logger.info("Worker shutdown complete")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
