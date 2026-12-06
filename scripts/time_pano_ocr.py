#!/usr/bin/env python3
"""Time TieredRecognizer on one equirect panorama. Prints JSON summary."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--out", default="/tmp/panoocr_results.json")
    parser.add_argument(
        "--bands",
        default=os.getenv("PANOCR_BANDS", "w,m,s,xs"),
        help="Comma-separated bands, e.g. w,m,s,xs",
    )
    parser.add_argument(
        "--sequential-unload",
        action="store_true",
        help="Unload engines between bands to fit small VRAM (slower, more realistic on 4GB)",
    )
    parser.add_argument(
        "--max-res",
        type=int,
        default=0,
        help="Cap crop resolution for small-GPU timing (0 = use band defaults)",
    )
    args = parser.parse_args()

    import torch
    from panoocr.pipeline import BANDS, TieredRecognizer
    from panoocr.pipeline.bands import BandSpec, perspectives_for_band
    from panoocr.image.gpu_e2p import project_perspectives
    from panoocr.image.perspectives import generate_perspectives
    from panoocr.confidence.stacker import ConfidenceStacker
    from panoocr.api.models import OCRResult
    from PIL import Image
    import numpy as np

    bands = [b.strip() for b in args.bands.split(",") if b.strip()]
    for b in bands:
        if b not in BANDS:
            raise SystemExit(f"unknown band {b}")

    def band_perspectives(band: BandSpec):
        res = band.resolution
        if args.max_res and args.max_res > 0:
            res = min(res, args.max_res)
        return generate_perspectives(
            fov=band.fov,
            resolution=res,
            overlap=0.5,
            pitch_angles=[0.0],
            vertical_fov=band.fov,
        )

    image_path = Path(args.image)
    equirect = np.array(Image.open(image_path).convert("RGB"))
    h, w = equirect.shape[:2]

    print(
        json.dumps(
            {
                "event": "start",
                "image": str(image_path),
                "size": [w, h],
                "bands": bands,
                "cuda": bool(torch.cuda.is_available()),
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2)
                if torch.cuda.is_available()
                else None,
                "e2p": os.getenv("PANOCR_E2P", "gpu"),
            }
        ),
        flush=True,
    )

    t0 = time.perf_counter()
    stacker = ConfidenceStacker()
    band_timings = []

    if args.sequential_unload:
        # Load/run one engine set per band, then unload — fits ~4GB cards better.
        for band_name in bands:
            band = BANDS[band_name]
            bt0 = time.perf_counter()
            rec = TieredRecognizer()
            # Only load engines needed for this band
            if "FLORENCE_2" in band.engines:
                rec._load_florence(junk_control=band.florence_junk_control)
            if "PADDLE_OCR" in band.engines:
                rec._load_paddle()
            if "RAPID_OCR" in band.engines:
                rec._load_rapid()
            rec._loaded = True
            load_s = time.perf_counter() - bt0

            perspectives = band_perspectives(band)
            pt0 = time.perf_counter()
            crops = project_perspectives(equirect, perspectives)
            proj_s = time.perf_counter() - pt0

            hits = 0
            et0 = time.perf_counter()
            for engine_key in band.engines:
                if engine_key == "FLORENCE_2":
                    rec._configure_florence_for_band(band)
                if engine_key not in rec._engines:
                    continue
                engine_hits = rec._run_engine_on_crops(engine_key, crops, perspectives)
                hits += len(engine_hits)
                for hit in engine_hits:
                    stacker.add(
                        hit,
                        band=band.name,
                        engine_native_confidence=hit.confidence,
                        florence_wide_seed=band.florence_wide_seed
                        and (hit.engine or "").startswith("FLORENCE"),
                    )
            infer_s = time.perf_counter() - et0
            rec.unload()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            band_timings.append(
                {
                    "band": band_name,
                    "views": len(perspectives),
                    "engines": list(band.engines),
                    "load_s": round(load_s, 2),
                    "project_s": round(proj_s, 2),
                    "infer_s": round(infer_s, 2),
                    "hits": hits,
                    "total_s": round(time.perf_counter() - bt0, 2),
                }
            )
            print(json.dumps({"event": "band_done", **band_timings[-1]}), flush=True)
        result = OCRResult(
            results=stacker.results(),
            image_path=str(image_path),
            perspective_presets=bands,
        )
    else:
        rec = TieredRecognizer()
        lt0 = time.perf_counter()
        rec.load()
        load_s = time.perf_counter() - lt0
        print(json.dumps({"event": "loaded", "load_s": round(load_s, 2)}), flush=True)
        rt0 = time.perf_counter()
        result = rec.recognize(str(image_path), bands=bands, show_progress=True)
        recognize_s = time.perf_counter() - rt0
        band_timings.append({"recognize_s": round(recognize_s, 2), "load_s": round(load_s, 2)})
        rec.unload()

    total_s = time.perf_counter() - t0
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    result.save_json(str(out))

    summary = {
        "event": "done",
        "total_s": round(total_s, 2),
        "detections": len(result.results),
        "out": str(out),
        "bands": bands,
        "band_timings": band_timings,
        "sample": [
            {
                "text": r.text,
                "confidence": round(float(r.confidence), 3),
                "yaw": round(float(r.yaw), 2),
                "pitch": round(float(r.pitch), 2),
                "engine": r.engine,
            }
            for r in list(result.results)[:15]
        ],
    }
    print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
