"""Multi-band multi-engine panorama OCR pipeline."""

from .bands import BANDS, BandSpec, resolve_bands
from .tiered_recognizer import TieredRecognizer

__all__ = ["BANDS", "BandSpec", "resolve_bands", "TieredRecognizer"]
