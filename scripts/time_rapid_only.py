#!/usr/bin/env python3
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from panoocr.api.models import OCRResult
from panoocr.confidence.stacker import ConfidenceStacker
from panoocr.engines.rapidocr_engine import RapidOCREngine
from panoocr.image.gpu_e2p import project_perspectives
from panoocr.image.perspectives import generate_perspectives


def main() -> int:
    img_path = "/input/pano.jpg"
    equi = np.array(Image.open(img_path).convert("RGB"))
    print(
        json.dumps(
            {
                "event": "start",
                "shape": list(equi.shape),
                "cuda": bool(torch.cuda.is_available()),
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            }
        ),
        flush=True,
    )
    stacker = ConfidenceStacker()
    bands = [("N1", 45.0, 1024), ("N2", 22.5, 1024)]
    t0 = time.perf_counter()
    engine = RapidOCREngine(config={"ocr_version": "PP-OCRv4"})
    print(
        json.dumps({"event": "loaded_rapid", "load_s": round(time.perf_counter() - t0, 2)}),
        flush=True,
    )
    timings = []
    for name, fov, res in bands:
        bt = time.perf_counter()
        pers = generate_perspectives(
            fov=fov, resolution=res, overlap=0.5, pitch_angles=[0.0], vertical_fov=fov
        )
        pt = time.perf_counter()
        crops = project_perspectives(equi, pers)
        proj = time.perf_counter() - pt
        hits = 0
        it = time.perf_counter()
        for crop, meta in zip(crops, pers):
            flats = engine.recognize(crop)
            hits += len(flats)
            for flat in flats:
                stacker.add(
                    flat.to_sphere(
                        meta.horizontal_fov,
                        meta.vertical_fov,
                        meta.yaw_offset,
                        meta.pitch_offset,
                    ),
                    band=name,
                    engine_native_confidence=flat.confidence,
                )
        infer = time.perf_counter() - it
        row = {
            "band": name,
            "views": len(pers),
            "project_s": round(proj, 2),
            "infer_s": round(infer, 2),
            "hits": hits,
            "total_s": round(time.perf_counter() - bt, 2),
        }
        timings.append(row)
        print(json.dumps({"event": "band_done", **row}), flush=True)

    total = time.perf_counter() - t0
    result = OCRResult(
        results=stacker.results(),
        image_path=img_path,
        perspective_presets=[b[0] for b in bands],
    )
    Path("/output").mkdir(exist_ok=True)
    result.save_json("/output/panoocr_results_rapid.json")
    print(
        json.dumps(
            {
                "event": "done",
                "total_s": round(total, 2),
                "detections": len(result.results),
                "band_timings": timings,
                "sample": [
                    {
                        "text": r.text,
                        "confidence": round(float(r.confidence), 3),
                        "yaw": round(float(r.yaw), 1),
                        "pitch": round(float(r.pitch), 1),
                        "engine": r.engine,
                    }
                    for r in list(result.results)[:25]
                ],
            }
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
