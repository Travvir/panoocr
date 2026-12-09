"""FOV band definitions for the tiered recognizer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

from ..image.perspectives import generate_perspectives
from ..image.models import PerspectiveMetadata


@dataclass(frozen=True)
class BandSpec:
    name: str
    fov: float
    resolution: int
    engines: Sequence[str]
    florence_junk_control: bool = False


_ALL_ENGINES = ("FLORENCE_2", "PADDLE_OCR", "RAPID_OCR")

BANDS: Dict[str, BandSpec] = {
    "w": BandSpec(
        name="w",
        fov=90.0,
        resolution=2048,
        engines=_ALL_ENGINES,
    ),
    "m": BandSpec(
        name="m",
        fov=60.0,
        resolution=2048,
        engines=_ALL_ENGINES,
        florence_junk_control=True,
    ),
    "s": BandSpec(
        name="s",
        fov=45.0,
        resolution=1536,
        engines=_ALL_ENGINES,
        florence_junk_control=True,
    ),
    "xs": BandSpec(
        name="xs",
        fov=22.5,
        resolution=1024,
        engines=_ALL_ENGINES,
        florence_junk_control=True,
    ),
}

DEFAULT_BANDS = ["w", "m", "s", "xs"]


def resolve_bands(params: dict | None) -> List[str]:
    """Resolve the band list from task parameters.

    ``bands`` is a list of ``w``, ``m``, ``s``, and ``xs``. When it is omitted,
    the run is ``w``, then ``m``, then ``s``, then ``xs``.
    """
    params = params or {}
    raw = params.get("bands")
    if raw is None:
        return list(DEFAULT_BANDS)
    bands = [str(b) for b in raw]
    if not bands:
        raise ValueError("bands must name at least one of w, m, s, xs")
    unknown = [b for b in bands if b not in BANDS]
    if unknown:
        raise ValueError(f"Unknown bands: {unknown}")
    return bands


def perspectives_for_band(band: BandSpec) -> List[PerspectiveMetadata]:
    return generate_perspectives(
        fov=band.fov,
        resolution=band.resolution,
        overlap=0.5,
        pitch_angles=[0.0],
        vertical_fov=band.fov,
    )
