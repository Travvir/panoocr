"""Tiered multi-engine panorama OCR with synthetic confidence."""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
from PIL import Image

from ..api.models import OCRResult
from ..confidence.stacker import ConfidenceStacker
from ..image.gpu_e2p import project_perspectives
from ..ocr.models import FlatOCRResult, SphereOCRResult
from .bands import BANDS, BandSpec, DEFAULT_BANDS, perspectives_for_band, resolve_bands

logger = logging.getLogger(__name__)

ENGINE_ORDER = ("FLORENCE_2", "PADDLE_OCR", "RAPID_OCR")


def _env_path(name: str, default: str) -> str:
    return os.getenv(name, default)


def _rss_mb() -> Optional[float]:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024.0, 1)
    except Exception:
        return None
    return None


def _cuda_mem_mb() -> Dict[str, Optional[float]]:
    out: Dict[str, Optional[float]] = {
        "cuda_alloc_mb": None,
        "cuda_reserved_mb": None,
        "cuda_peak_alloc_mb": None,
        "cuda_peak_reserved_mb": None,
    }
    try:
        import torch

        if not torch.cuda.is_available():
            return out
        out["cuda_alloc_mb"] = round(torch.cuda.memory_allocated() / (1024**2), 1)
        out["cuda_reserved_mb"] = round(torch.cuda.memory_reserved() / (1024**2), 1)
        out["cuda_peak_alloc_mb"] = round(
            torch.cuda.max_memory_allocated() / (1024**2), 1
        )
        out["cuda_peak_reserved_mb"] = round(
            torch.cuda.max_memory_reserved() / (1024**2), 1
        )
    except Exception:
        pass
    return out


def _log_resources(prefix: str, **extra: Any) -> None:
    """INFO snapshot for docker log watching (timing extras + RSS/VRAM)."""
    fields: Dict[str, Any] = {"rss_mb": _rss_mb(), **_cuda_mem_mb()}
    fields.update(extra)
    parts = [f"{key}={value}" for key, value in fields.items() if value is not None]
    logger.info("%s %s", prefix, " ".join(parts))


class TieredRecognizer:
    """Run FOV bands with Florence / Paddle / Rapid and stack confidence."""

    def __init__(
        self,
        *,
        florence_dir: Optional[str] = None,
        paddle_dir: Optional[str] = None,
        rapid_dir: Optional[str] = None,
        device: Optional[str] = None,
    ) -> None:
        self.florence_dir = florence_dir or _env_path(
            "PANOCR_FLORENCE_DIR", "/weights/panoocr/florence2-large"
        )
        self.paddle_dir = paddle_dir or _env_path(
            "PANOCR_PADDLE_DIR", "/weights/panoocr/paddleocr"
        )
        self.rapid_dir = rapid_dir or _env_path(
            "PANOCR_RAPID_DIR", "/weights/panoocr/rapidocr"
        )
        self.device = device
        self._engines: Dict[str, object] = {}
        self._loaded = False

    def load(self) -> None:
        """Load engines once and keep them resident."""
        if self._loaded:
            return
        _log_resources("tiered_load_start")
        t0 = time.perf_counter()
        t_eng = time.perf_counter()
        self._load_florence(junk_control=False)
        _log_resources(
            "tiered_engine_loaded",
            engine="FLORENCE_2",
            load_s=round(time.perf_counter() - t_eng, 2),
        )
        t_eng = time.perf_counter()
        self._load_paddle()
        _log_resources(
            "tiered_engine_loaded",
            engine="PADDLE_OCR",
            load_s=round(time.perf_counter() - t_eng, 2),
        )
        t_eng = time.perf_counter()
        self._load_rapid()
        _log_resources(
            "tiered_engine_loaded",
            engine="RAPID_OCR",
            load_s=round(time.perf_counter() - t_eng, 2),
        )
        self._loaded = True
        _log_resources(
            "tiered_load_done",
            load_s=round(time.perf_counter() - t0, 2),
        )

    def unload(self) -> None:
        """Drop engine references for VRAM release."""
        for key, engine in list(self._engines.items()):
            try:
                if hasattr(engine, "model") and getattr(engine, "model") is not None:
                    try:
                        engine.model.to("cpu")  # type: ignore[attr-defined]
                    except Exception:
                        pass
                    engine.model = None  # type: ignore[attr-defined]
                if hasattr(engine, "processor"):
                    engine.processor = None  # type: ignore[attr-defined]
            except Exception:
                pass
            self._engines.pop(key, None)
        self._loaded = False

    def _florence_model_source(self) -> str:
        if os.path.isdir(self.florence_dir) and os.path.isfile(
            os.path.join(self.florence_dir, "config.json")
        ):
            logger.info("Florence weights local=%s", self.florence_dir)
            return self.florence_dir
        model_id = os.getenv("FLORENCE2_MODEL_ID", "microsoft/Florence-2-large")
        logger.warning(
            "Florence dir %s has no config.json; using cached hub id %s under %s",
            self.florence_dir,
            model_id,
            os.environ.get("HF_HOME", ""),
        )
        return model_id

    def _load_florence(self, junk_control: bool) -> None:
        from ..engines.florence2 import Florence2OCREngine

        model_id = self._florence_model_source()
        config = {
            "model_id": model_id,
            "local_files_only": os.path.isdir(model_id),
            "device": self.device,
            "num_beams": 1 if junk_control else 1,
            "max_new_tokens": 512 if junk_control else 1024,
            "clear_cuda_cache": False,
        }
        # Single Florence instance; generation knobs switched per band via attributes
        if "FLORENCE_2" not in self._engines:
            self._engines["FLORENCE_2"] = Florence2OCREngine(config=config)
        else:
            engine = self._engines["FLORENCE_2"]
            engine.num_beams = config["num_beams"]  # type: ignore[attr-defined]
            engine.max_new_tokens = config["max_new_tokens"]  # type: ignore[attr-defined]

    def _load_paddle(self) -> None:
        if "PADDLE_OCR" in self._engines:
            return
        from ..engines.paddleocr import PaddleOCREngine

        config: dict = {
            "language_preference": "en",
            "ocr_version": "PP-OCRv4",
            # Prefer GPU when paddlepaddle-gpu is installed (see Dockerfile cu129).
            "device": os.getenv("PANOCR_PADDLE_DEVICE") or None,
        }
        # PaddleX downloads official models into this directory once.
        os.environ["PADDLE_PDX_CACHE_HOME"] = self.paddle_dir
        os.makedirs(self.paddle_dir, exist_ok=True)
        det_dir = os.path.join(self.paddle_dir, "det")
        rec_dir = os.path.join(self.paddle_dir, "rec")
        if os.path.isdir(det_dir):
            config["text_detection_model_dir"] = det_dir
        if os.path.isdir(rec_dir):
            config["text_recognition_model_dir"] = rec_dir
        logger.info("PaddleOCR cache=%s", self.paddle_dir)
        engine = PaddleOCREngine(config=config)
        logger.info("PaddleOCR device=%s", getattr(engine, "device", "?"))
        self._engines["PADDLE_OCR"] = engine

    def _load_rapid(self) -> None:
        if "RAPID_OCR" in self._engines:
            return
        from ..engines.rapidocr_engine import RapidOCREngine

        config: dict = {"ocr_version": "PP-OCRv4"}
        if os.path.isdir(self.rapid_dir):
            config["model_dir"] = self.rapid_dir
        self._engines["RAPID_OCR"] = RapidOCREngine(config=config)

    def _configure_florence_for_band(self, band: BandSpec) -> None:
        engine = self._engines.get("FLORENCE_2")
        if engine is None:
            return
        if band.florence_junk_control:
            engine.num_beams = 1  # type: ignore[attr-defined]
            engine.max_new_tokens = 512  # type: ignore[attr-defined]
        else:
            engine.num_beams = 1  # type: ignore[attr-defined]
            engine.max_new_tokens = 1024  # type: ignore[attr-defined]

    def _run_engine_on_crops(
        self,
        engine_key: str,
        crops: Sequence[Image.Image],
        perspectives,
    ) -> List[SphereOCRResult]:
        engine = self._engines[engine_key]
        sphere_hits: List[SphereOCRResult] = []
        for crop, meta in zip(crops, perspectives):
            flat_results: List[FlatOCRResult] = engine.recognize(crop)  # type: ignore[attr-defined]
            for flat in flat_results:
                # Normalize engine tag for stacker boosts
                if flat.engine and flat.engine.startswith("RAPID"):
                    # keep RAPID_OCR_V4/V5 tags
                    pass
                elif engine_key == "RAPID_OCR" and not flat.engine:
                    flat.engine = "RAPID_OCR"
                elif engine_key == "PADDLE_OCR":
                    flat.engine = flat.engine or "PADDLE_OCR"
                elif engine_key == "FLORENCE_2":
                    flat.engine = "FLORENCE_2"
                sphere_hits.append(
                    flat.to_sphere(
                        horizontal_fov=meta.horizontal_fov,
                        vertical_fov=meta.vertical_fov,
                        yaw_offset=meta.yaw_offset,
                        pitch_offset=meta.pitch_offset,
                    )
                )
        return sphere_hits

    def recognize(
        self,
        image: Union[str, Image.Image, np.ndarray],
        bands: Optional[Sequence[str]] = None,
        *,
        params: Optional[dict] = None,
        show_progress: bool = True,
    ) -> OCRResult:
        """Run tiered OCR and return JSON-compatible OCRResult."""
        self.load()

        if bands is None:
            band_names = resolve_bands(params)
        else:
            band_names = list(bands)
            for name in band_names:
                if name not in BANDS:
                    raise ValueError(f"Unknown band: {name}")

        if isinstance(image, str):
            image_path = image
            equirect = np.array(Image.open(image).convert("RGB"))
        elif isinstance(image, Image.Image):
            image_path = None
            equirect = np.array(image.convert("RGB"))
        else:
            image_path = None
            equirect = image

        recognize_t0 = time.perf_counter()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass

        h, w = int(equirect.shape[0]), int(equirect.shape[1])
        plan = []
        for band_name in band_names:
            band = BANDS[band_name]
            perspectives = perspectives_for_band(band)
            plan.append((band, perspectives))
        _log_resources(
            "tiered_recognize_start",
            bands=",".join(band_names),
            views=sum(len(perspectives) for _, perspectives in plan),
            pano_w=w,
            pano_h=h,
        )

        pending: List[tuple] = []
        for engine_key in ENGINE_ORDER:
            jobs = [
                (band, perspectives)
                for band, perspectives in plan
                if engine_key in band.engines
            ]
            if not jobs:
                continue
            if engine_key not in self._engines:
                logger.warning("Engine %s not loaded; skipping", engine_key)
                continue
            view_count = sum(len(perspectives) for _, perspectives in jobs)
            project_s = 0.0
            hits_n = 0
            eng_t0 = time.perf_counter()
            try:
                for band, perspectives in jobs:
                    if engine_key == "FLORENCE_2":
                        self._configure_florence_for_band(band)
                    proj_t0 = time.perf_counter()
                    crops = project_perspectives(equirect, perspectives)
                    project_s += time.perf_counter() - proj_t0
                    hits = self._run_engine_on_crops(engine_key, crops, perspectives)
                    del crops
                    hits_n += len(hits)
                    wide = band.florence_wide_seed and engine_key == "FLORENCE_2"
                    for hit in hits:
                        pending.append((hit, band.name, wide))
            except Exception as exc:
                _log_resources(
                    "tiered_engine_failed",
                    engine=engine_key,
                    views=view_count,
                    infer_s=round(time.perf_counter() - eng_t0, 2),
                    error=type(exc).__name__,
                )
                logger.exception(
                    "Engine %s failed; continuing with other engines", engine_key
                )
                continue
            _log_resources(
                "tiered_engine_done",
                engine=engine_key,
                bands=",".join(band.name for band, _ in jobs),
                views=view_count,
                hits=hits_n,
                project_s=round(project_s, 2),
                infer_s=round(time.perf_counter() - eng_t0 - project_s, 2),
            )

        stacker = ConfidenceStacker()
        stack_t0 = time.perf_counter()
        for hit, band_name, wide in pending:
            stacker.add(
                hit,
                band=band_name,
                engine_native_confidence=hit.confidence,
                florence_wide_seed=wide,
            )
        del pending
        _log_resources(
            "tiered_stack_done",
            hits=len(stacker),
            stack_s=round(time.perf_counter() - stack_t0, 2),
        )
        results = stacker.results()
        _log_resources(
            "tiered_recognize_done",
            bands=",".join(band_names),
            detections=len(results),
            total_s=round(time.perf_counter() - recognize_t0, 2),
        )
        return OCRResult(
            results=results,
            image_path=image_path,
            perspective_preset=None,
            perspective_presets=band_names,
        )
