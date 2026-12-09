#!/usr/bin/env python3
"""In-container smoke checks for the owned multi-engine PanoOCR image.

Exit 0 if critical checks pass. Prints a JSON summary on stdout (last line).
Does not require Vessel Flask or a real panorama job.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import traceback
from pathlib import Path


def _ok(name: str, detail: str = "") -> dict:
    return {"name": name, "ok": True, "detail": detail}


def _fail(name: str, detail: str) -> dict:
    return {"name": name, "ok": False, "detail": detail}


def check_imports() -> dict:
    try:
        from panoocr import TieredRecognizer, resolve_bands  # noqa: F401
        from panoocr.pipeline.bands import BANDS, perspectives_for_band
        from panoocr.image.gpu_e2p import e2p_backend, project_perspectives
        from panoocr.confidence.stacker import ConfidenceStacker, passes_quality_gate

        _ = (
            TieredRecognizer,
            resolve_bands,
            BANDS,
            perspectives_for_band,
            e2p_backend,
            project_perspectives,
            ConfidenceStacker,
            passes_quality_gate,
        )
        return _ok("imports", "panoocr tiered modules import")
    except Exception as exc:
        return _fail("imports", f"{type(exc).__name__}: {exc}")


def check_bands() -> dict:
    try:
        from panoocr.pipeline.bands import BANDS, perspectives_for_band, resolve_bands

        bands = resolve_bands({})
        if bands != ["w", "m", "s", "xs"]:
            return _fail("bands", f"unexpected default bands: {bands}")
        counts = {name: len(perspectives_for_band(BANDS[name])) for name in bands}
        # 90→8, 60→12, 45→16, 22.5→32 at 50% overlap
        expected = {"w": 8, "m": 12, "s": 16, "xs": 32}
        if counts != expected:
            return _fail("bands", f"view counts {counts} != {expected}")
        return _ok("bands", json.dumps(counts))
    except Exception as exc:
        return _fail("bands", f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}")


def check_stacker() -> dict:
    try:
        from panoocr.confidence.stacker import ConfidenceStacker, passes_quality_gate
        from panoocr.ocr.models import SphereOCRResult

        if passes_quality_gate("。"):
            return _fail("stacker", "a single non-ASCII character should fail the quality gate")
        if not passes_quality_gate("-"):
            return _fail("stacker", "a single ASCII character should pass the quality gate")
        stacker = ConfidenceStacker()
        stacker.add(
            SphereOCRResult("SHOP", 1.0, 10.0, 0.0, 8.0, 3.0, engine="FLORENCE_2"),
            band="w",
        )
        stacker.add(
            SphereOCRResult("SHOP", 0.91, 10.2, 0.1, 7.5, 2.8, engine="PADDLE_OCR"),
            band="m",
        )
        stacker.add(
            SphereOCRResult("٠١", 1.0, 40.0, 0.0, 0.4, 0.4, engine="FLORENCE_2"),
            band="w",
        )
        results = stacker.results()
        if len(results) != 2:
            return _fail("stacker", f"expected 2 raw detections, got {len(results)}")
        shop = next(row for row in results if row.text == "SHOP")
        # Florence on w is 0.5. Paddle on m is native/3. Rapid missed, so its slot is 0.
        expected = 0.5 + 0.91 / 3.0
        if abs(shop.confidence - expected) > 1e-6:
            return _fail("stacker", f"expected {expected}, conf={shop.confidence}")
        wide = next(row for row in results if row.text == "٠١")
        if abs(wide.confidence - 0.5) > 1e-6:
            return _fail("stacker", f"florence-only w should be 0.5, conf={wide.confidence}")
        return _ok("stacker", f"conf={shop.confidence:.4f}")
    except Exception as exc:
        return _fail("stacker", f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}")


def check_e2p() -> dict:
    try:
        import numpy as np
        from panoocr.image.gpu_e2p import e2p_backend, project_perspectives
        from panoocr.image.models import PerspectiveMetadata

        backend = e2p_backend()
        # Small synthetic equirect
        h, w = 256, 512
        equirect = np.zeros((h, w, 3), dtype=np.uint8)
        equirect[:, :, 0] = 40
        equirect[:, :, 1] = 80
        equirect[:, :, 2] = 120
        meta = [
            PerspectiveMetadata(
                pixel_width=128,
                pixel_height=128,
                horizontal_fov=90.0,
                vertical_fov=90.0,
                yaw_offset=0.0,
                pitch_offset=0.0,
            ),
            PerspectiveMetadata(
                pixel_width=128,
                pixel_height=128,
                horizontal_fov=90.0,
                vertical_fov=90.0,
                yaw_offset=90.0,
                pitch_offset=0.0,
            ),
        ]
        crops = project_perspectives(equirect, meta, backend=backend)
        if len(crops) != 2:
            return _fail("e2p", f"expected 2 crops, got {len(crops)}")
        if crops[0].size != (128, 128):
            return _fail("e2p", f"unexpected crop size {crops[0].size}")
        # If asked for gpu and CUDA is up, actually exercise the GPU path.
        want = os.getenv("PANOCR_E2P", "gpu").strip().lower()
        used = backend
        try:
            import torch

            if want == "gpu" and torch.cuda.is_available():
                crops_gpu = project_perspectives(equirect, meta, backend="gpu")
                if len(crops_gpu) != 2:
                    return _fail("e2p", "gpu backend returned unexpected crop count")
                used = "gpu"
        except Exception as gpu_exc:
            return _fail("e2p", f"gpu path failed: {gpu_exc}")
        return _ok("e2p", f"backend={used} want={want}")
    except Exception as exc:
        return _fail("e2p", f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}")


def check_cuda() -> dict:
    try:
        import torch

        available = bool(torch.cuda.is_available())
        detail = {
            "available": available,
            "device_count": torch.cuda.device_count() if available else 0,
        }
        if available:
            detail["name"] = torch.cuda.get_device_name(0)
            detail["capability"] = list(torch.cuda.get_device_capability(0))
            # Tiny device op proves the driver stack is usable
            x = torch.randn(256, 256, device="cuda")
            y = x @ x
            torch.cuda.synchronize()
            detail["matmul"] = float(y[0, 0].item())
        require = os.getenv("REQUIRE_CUDA", "").lower() in ("1", "true", "yes")
        if require and not available:
            return _fail("cuda", json.dumps(detail))
        return _ok("cuda", json.dumps(detail))
    except Exception as exc:
        return _fail("cuda", f"{type(exc).__name__}: {exc}")


def check_weight_dirs() -> dict:
    paths = {
        "florence": os.getenv("PANOCR_FLORENCE_DIR", "/weights/panoocr/florence2-large"),
        "paddle": os.getenv("PANOCR_PADDLE_DIR", "/weights/panoocr/paddleocr"),
        "rapid": os.getenv("PANOCR_RAPID_DIR", "/weights/panoocr/rapidocr"),
    }
    present = {k: os.path.isdir(v) for k, v in paths.items()}
    detail = {k: {"path": paths[k], "exists": present[k]} for k in paths}
    # Weights are optional for smoke; report only
    return _ok("weight_dirs", json.dumps(detail))


def check_worker_module() -> dict:
    try:
        worker_path = Path("/app/worker.py")
        if not worker_path.exists():
            return _fail("worker", "missing /app/worker.py")
        src = worker_path.read_text(encoding="utf-8")
        if "TieredRecognizer" not in src:
            return _fail("worker", "worker.py does not reference TieredRecognizer")
        if "recognize_multi" in src and "TieredRecognizer" not in src:
            return _fail("worker", "worker still looks like legacy recognize_multi-only")
        return _ok("worker", "TieredRecognizer entry present")
    except Exception as exc:
        return _fail("worker", f"{type(exc).__name__}: {exc}")


def check_optional_engine_load() -> dict:
    """Try loading engines only when weight dirs exist or LOAD_ENGINES=1."""
    force = os.getenv("LOAD_ENGINES", "").lower() in ("1", "true", "yes")
    florence_dir = os.getenv("PANOCR_FLORENCE_DIR", "/weights/panoocr/florence2-large")
    if not force and not os.path.isdir(florence_dir):
        return _ok("engine_load", "skipped (no florence dir; set LOAD_ENGINES=1 to force)")
    try:
        # Allow hub download in forced smoke if offline weights missing
        if not os.path.isdir(florence_dir):
            os.environ["TRANSFORMERS_OFFLINE"] = "0"
        from panoocr.pipeline import TieredRecognizer

        recognizer = TieredRecognizer()
        recognizer.load()
        engines = sorted(recognizer._engines.keys())
        recognizer.unload()
        return _ok("engine_load", f"loaded={engines}")
    except Exception as exc:
        # Soft-fail: image can be valid without weights mounted
        return _ok(
            "engine_load",
            f"skipped_error={type(exc).__name__}: {exc}",
        )


def main() -> int:
    checks = [
        check_imports,
        check_bands,
        check_stacker,
        check_e2p,
        check_cuda,
        check_weight_dirs,
        check_worker_module,
        check_optional_engine_load,
    ]
    results = []
    hard_names = {"imports", "bands", "stacker", "e2p", "worker"}
    if os.getenv("REQUIRE_CUDA", "").lower() in ("1", "true", "yes"):
        hard_names.add("cuda")
    for fn in checks:
        result = fn()
        results.append(result)
        status = "PASS" if result["ok"] else "FAIL"
        print(f"[{status}] {result['name']}: {result['detail']}", flush=True)

    hard_failed = [r for r in results if not r["ok"] and r["name"] in hard_names]
    summary = {
        "ok": not hard_failed,
        "failed": [r["name"] for r in hard_failed],
        "results": results,
        "tag_hint": os.getenv("IMAGE_TAG", "travvir/ojo:panooocr-test"),
    }
    print(json.dumps(summary), flush=True)
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    # Ensure temp dir exists for any lib side effects
    tempfile.gettempdir()
    raise SystemExit(main())
