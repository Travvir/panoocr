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
    florence_wide_seed: bool = False
    florence_junk_control: bool = False


BANDS: Dict[str, BandSpec] = {
    "w": BandSpec(
        name="w",
        fov=90.0,
        resolution=2048,
        engines=("FLORENCE_2",),
        florence_wide_seed=True,
    ),
    "m": BandSpec(
        name="m",
        fov=60.0,
        resolution=2048,
        engines=("FLORENCE_2", "PADDLE_OCR", "RAPID_OCR"),
        florence_junk_control=True,
    ),
    "s": BandSpec(
        name="s",
        fov=45.0,
        resolution=1536,
        engines=("PADDLE_OCR", "RAPID_OCR"),
    ),
    "xs": BandSpec(
        name="xs",
        fov=22.5,
        resolution=1024,
        engines=("PADDLE_OCR", "RAPID_OCR"),
    ),
}

DEFAULT_BANDS = ["w", "m", "s", "xs"]

# Older names from the first tiered cut.
BAND_ALIASES = {
    "W": "w",
    "M": "m",
    "N1": "s",
    "N2": "xs",
    "S": "s",
    "XS": "xs",
}

# Legacy vessel boolean presets → bands
LEGACY_PRESET_TO_BANDS = {
    "wideangle": ["w"],
    "zoomed_out": ["m"],
    "default": ["s"],
    "zoomed_in": ["xs"],
}


def resolve_bands(params: dict | None) -> List[str]:
    """Resolve band list from task parameters.

    Prefers ``bands`` list. Falls back to legacy zoomed_in/default/zoomed_out/wideangle
    booleans (default True each → all bands).
    """
    params = params or {}
    if "bands" in params and params["bands"]:
        bands = [BAND_ALIASES.get(str(b), str(b)) for b in params["bands"]]
        unknown = [b for b in bands if b not in BANDS]
        if unknown:
            raise ValueError(f"Unknown bands: {unknown}")
        return bands

    selected: List[str] = []
    for key, mapped in LEGACY_PRESET_TO_BANDS.items():
        if params.get(key, True):
            selected.extend(mapped)
    # Preserve w, m, s, xs order unique
    ordered = []
    for name in DEFAULT_BANDS:
        if name in selected and name not in ordered:
            ordered.append(name)
    if not ordered:
        raise ValueError("At least one band / perspective preset must be enabled")
    return ordered


def perspectives_for_band(band: BandSpec) -> List[PerspectiveMetadata]:
    return generate_perspectives(
        fov=band.fov,
        resolution=band.resolution,
        overlap=0.5,
        pitch_angles=[0.0],
        vertical_fov=band.fov,
    )
