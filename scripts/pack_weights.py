#!/usr/bin/env python3
"""Download and layout offline weights for Vessel /weights/panoocr.

Run on a networked machine, then upload to R2:

  aws s3 cp --recursive ./pack_out/ s3://travvir-storage/model_weights/panoocr/ \\
    --endpoint-url \"$R2_ENDPOINT\"
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


def _run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.check_call(cmd)


def pack_florence(out_dir: Path, model_id: str) -> None:
    from huggingface_hub import snapshot_download

    target = out_dir / "florence2-large"
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=model_id,
        local_dir=str(target),
        local_dir_use_symlinks=False,
    )
    print(f"Florence snapshot at {target}")


def pack_paddle(out_dir: Path) -> None:
    """Best-effort: instantiate PaddleOCR once so it caches models, then copy."""
    target = out_dir / "paddleocr"
    target.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
    try:
        from paddleocr import PaddleOCR

        PaddleOCR(lang="en", ocr_version="PP-OCRv4")
    except Exception as exc:
        print(f"WARNING: could not warm PaddleOCR cache: {exc}", file=sys.stderr)
        (target / "README.txt").write_text(
            "Place PaddleOCR det/ and rec/ model dirs here.\n"
            "Set text_detection_model_dir / text_recognition_model_dir accordingly.\n"
        )
        return
    cache = Path.home() / ".paddlex"
    if cache.exists():
        dest = target / "paddlex_cache"
        if dest.exists():
            shutil.rmtree(dest)
        shutil.copytree(cache, dest)
        print(f"Copied Paddle cache stub to {dest}")
    (target / "README.txt").write_text(
        "Prefer explicit det/ and rec/ folders for fully offline Vessel boots.\n"
    )


def pack_rapid(out_dir: Path) -> None:
    target = out_dir / "rapidocr"
    target.mkdir(parents=True, exist_ok=True)
    try:
        from rapidocr import RapidOCR

        RapidOCR()
    except Exception as exc:
        print(f"WARNING: could not warm RapidOCR: {exc}", file=sys.stderr)
    (target / "README.txt").write_text(
        "Copy RapidOCR ONNX models into this directory for offline use.\n"
        "Worker passes Global.model_dir=/weights/panoocr/rapidocr when present.\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        default="./pack_out",
        help="Output directory mirroring /weights/panoocr layout",
    )
    parser.add_argument(
        "--florence-id",
        default="microsoft/Florence-2-large",
        help="HuggingFace Florence model id",
    )
    args = parser.parse_args()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    pack_florence(out_dir, args.florence_id)
    pack_paddle(out_dir)
    pack_rapid(out_dir)

    print("\nUpload with:")
    print(
        f'  aws s3 cp --recursive {out_dir}/ '
        f's3://travvir-storage/model_weights/panoocr/ --endpoint-url "$R2_ENDPOINT"'
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
