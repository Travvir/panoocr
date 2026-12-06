#!/usr/bin/env python3
"""Optional heavy check: download/load engines and run one Florence crop on GPU."""

from __future__ import annotations

import os
import traceback
from pathlib import Path


def main() -> int:
    import torch

    print(
        "cuda",
        torch.cuda.is_available(),
        torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        flush=True,
    )
    if torch.cuda.is_available():
        print(
            "vram_gb",
            round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2),
            flush=True,
        )

    florence_dir = Path(os.environ.get("PANOCR_FLORENCE_DIR", "/weights/panoocr/florence2-large"))
    if not florence_dir.exists() or not any(florence_dir.iterdir()):
        print("downloading florence snapshot...", flush=True)
        from huggingface_hub import snapshot_download

        florence_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            "microsoft/Florence-2-large",
            local_dir=str(florence_dir),
            local_dir_use_symlinks=False,
        )
        print("florence download done", flush=True)

    import numpy as np
    from PIL import Image

    from panoocr.image.gpu_e2p import project_perspectives
    from panoocr.image.models import PerspectiveMetadata
    from panoocr.pipeline import TieredRecognizer

    rec = TieredRecognizer()
    try:
        rec.load()
        print("engines", sorted(rec._engines.keys()), flush=True)
        equi = np.random.randint(0, 255, (512, 1024, 3), dtype=np.uint8)
        metas = [
            PerspectiveMetadata(
                pixel_width=256,
                pixel_height=256,
                horizontal_fov=90.0,
                vertical_fov=90.0,
                yaw_offset=0.0,
                pitch_offset=0.0,
            )
        ]
        crops = project_perspectives(equi, metas, backend="gpu")
        print("e2p_crop", crops[0].size, flush=True)
        print("ENGINE_LOAD_OK", sorted(rec._engines.keys()), flush=True)

        # On small laptop GPUs, resident Florence+Paddle+Rapid can fill VRAM.
        # Try Florence infer; treat CUDA OOM as a soft failure when VRAM < 8GB.
        try:
            fl = rec._engines["FLORENCE_2"]
            out = fl.recognize(crops[0])
            print("florence_hits", len(out), flush=True)
            print("ENGINE_INFER_OK", flush=True)
            return 0
        except torch.cuda.OutOfMemoryError as oom:
            vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
            print("ENGINE_INFER_OOM", str(oom).split("\n")[0], flush=True)
            if vram_gb < 8.0:
                print(
                    "ENGINE_INFER_SOFT_SKIP",
                    f"vram_gb={vram_gb:.2f} (<8); load succeeded, infer OOM expected on this GPU",
                    flush=True,
                )
                return 0
            return 1
    except Exception as exc:
        traceback.print_exc()
        print("ENGINE_LOAD_FAIL", type(exc).__name__, exc, flush=True)
        return 1
    finally:
        try:
            rec.unload()
        except Exception:
            pass
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            print(
                "mem_alloc_mb",
                round(torch.cuda.memory_allocated() / 1024**2, 1),
                flush=True,
            )


if __name__ == "__main__":
    raise SystemExit(main())
