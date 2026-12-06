"""Merge sphere OCR hits and assign synthetic corroboration confidence."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional

from ..ocr.models import SphereOCRResult


def _box_area(width: float, height: float) -> float:
    return abs(width) * abs(height)


def _interval_overlap(center_a: float, size_a: float, center_b: float, size_b: float) -> float:
    """Overlap length of two 1D intervals given center and full size."""
    half_a = abs(size_a) * 0.5
    half_b = abs(size_b) * 0.5
    left = max(center_a - half_a, center_b - half_b)
    right = min(center_a + half_a, center_b + half_b)
    return right - left


def _interval_contains(outer_c: float, outer_s: float, inner_c: float, inner_s: float) -> bool:
    """True when the inner interval sits fully inside the outer one."""
    outer_half = abs(outer_s) * 0.5
    inner_half = abs(inner_s) * 0.5
    return (
        inner_c - inner_half >= outer_c - outer_half - 1e-3
        and inner_c + inner_half <= outer_c + outer_half + 1e-3
    )


def passes_quality_gate(text: str) -> bool:
    """Drop empty / single punctuation junk."""
    raw = (text or "").strip()
    if not raw:
        return False
    if len(raw) == 1 and not raw.isalnum():
        return False
    return True


@dataclass
class StackedDetection:
    text: str
    confidence: float
    yaw: float
    pitch: float
    width: float
    height: float
    engine: str
    engines: List[str] = field(default_factory=list)
    band: Optional[str] = None
    source_engine_scores: dict = field(default_factory=dict)
    engine_texts: dict = field(default_factory=dict)

    def to_sphere(self) -> SphereOCRResult:
        result = SphereOCRResult(
            text=self.text,
            confidence=self.confidence,
            yaw=self.yaw,
            pitch=self.pitch,
            width=self.width,
            height=self.height,
            engine=self.engine,
        )
        # Optional extras consumed by OCRResult.to_dict if present on object
        result.engines = list(self.engines)  # type: ignore[attr-defined]
        result.band = self.band  # type: ignore[attr-defined]
        result.source_engine_scores = dict(self.source_engine_scores)  # type: ignore[attr-defined]
        return result


class ConfidenceStacker:
    """Master list of sphere detections with synthetic confidence."""

    BOOSTS = {
        "FLORENCE_2": 0.15,
        "PADDLE_OCR": 0.35,
        "RAPID_OCR_V4": 0.25,
        "RAPID_OCR_V5": 0.25,
        "RAPID_OCR": 0.25,
    }

    def __init__(
        self,
        merge_intersection_ratio: float = 0.25,
        text_similarity: float = 0.5,
        drop_max_dim_deg: float = 1.0,
        wide_high_conf_min_deg: float = 4.0,
    ) -> None:
        self.merge_intersection_ratio = merge_intersection_ratio
        self.text_similarity = text_similarity
        self.drop_max_dim_deg = drop_max_dim_deg
        self.wide_high_conf_min_deg = wide_high_conf_min_deg
        self._items: List[StackedDetection] = []

    def _intersection_ratio(
        self, a: StackedDetection, b: SphereOCRResult
    ) -> Optional[float]:
        """Axis-aligned yaw/pitch overlap over the smaller box.

        The stored boxes are already axis-aligned in degrees. Doing this in
        floats avoids a GeoPandas overlay (CRS transform + shapely) per pair,
        which dominated task time on full panoramas.
        """
        area_a = abs(a.width) * abs(a.height)
        area_b = abs(b.width) * abs(b.height)
        if area_a <= 0.0 or area_b <= 0.0:
            return None
        denom = min(area_a, area_b)
        best = 0.0
        # Yaw wraps at ±180; try the hit shifted by a full turn.
        for yaw_shift in (0.0, 360.0, -360.0):
            yaw_b = b.yaw + yaw_shift
            overlap_w = _interval_overlap(a.yaw, a.width, yaw_b, b.width)
            if overlap_w <= 0.0:
                continue
            overlap_h = _interval_overlap(a.pitch, a.height, b.pitch, b.height)
            if overlap_h <= 0.0:
                continue
            best = max(best, (overlap_w * overlap_h) / denom)
        if best <= 0.0:
            return None
        return best

    def _contains(self, outer: StackedDetection, inner: SphereOCRResult) -> bool:
        if not _interval_contains(outer.pitch, outer.height, inner.pitch, inner.height):
            return False
        for yaw_shift in (0.0, 360.0, -360.0):
            if _interval_contains(outer.yaw, outer.width, inner.yaw + yaw_shift, inner.width):
                return True
        return False

    def _hit_contains(self, outer: SphereOCRResult, inner: StackedDetection) -> bool:
        if not _interval_contains(outer.pitch, outer.height, inner.pitch, inner.height):
            return False
        for yaw_shift in (0.0, 360.0, -360.0):
            if _interval_contains(outer.yaw, outer.width, inner.yaw + yaw_shift, inner.width):
                return True
        return False

    def _note_text(self, item: StackedDetection, engine: str, text: str) -> None:
        cleaned = (text or "").strip()
        if cleaned:
            item.engine_texts[engine] = cleaned

    def _absorb(self, item: StackedDetection, hit: SphereOCRResult, engine: str, native: float) -> None:
        """Fold hit into item. Keep the larger box; text is chosen later."""
        item.confidence = min(1.0, item.confidence + self._engine_boost(engine))
        if engine not in item.engines:
            item.engines.append(engine)
        item.source_engine_scores[engine] = native
        self._note_text(item, engine, hit.text)
        if _box_area(hit.width, hit.height) > _box_area(item.width, item.height):
            item.yaw = hit.yaw
            item.pitch = hit.pitch
            item.width = hit.width
            item.height = hit.height

    def _find_merge_index(self, hit: SphereOCRResult) -> Optional[int]:
        best_idx = None
        best_ratio = -1.0
        for idx, item in enumerate(self._items):
            ratio = self._intersection_ratio(item, hit)
            if ratio is None or ratio < self.merge_intersection_ratio:
                continue
            if ratio > best_ratio:
                best_ratio = ratio
                best_idx = idx
        return best_idx

    def _engine_boost(self, engine: str) -> float:
        if engine in self.BOOSTS:
            return self.BOOSTS[engine]
        if engine.startswith("RAPID"):
            return self.BOOSTS["RAPID_OCR"]
        if engine.startswith("PADDLE"):
            return self.BOOSTS["PADDLE_OCR"]
        if engine.startswith("FLORENCE"):
            return self.BOOSTS["FLORENCE_2"]
        return 0.15

    def _prefer_engine(self, current: str, incoming: str) -> str:
        if current.startswith("FLORENCE") or incoming.startswith("FLORENCE"):
            return current if current.startswith("FLORENCE") else incoming
        return incoming or current

    def _new_item(
        self,
        hit: SphereOCRResult,
        band: str,
        engine: str,
        native: float,
        florence_wide_seed: bool,
        max_dim: float,
    ) -> Optional[StackedDetection]:
        if florence_wide_seed and max_dim >= self.wide_high_conf_min_deg:
            # w starts at 0.7. A hit from m, s, or xs inside the box bumps it.
            synth = 0.7
        else:
            synth = 0.3
            if max_dim < self.drop_max_dim_deg:
                return None
        text = (hit.text or "").strip()
        return StackedDetection(
            text=text,
            confidence=synth,
            yaw=hit.yaw,
            pitch=hit.pitch,
            width=hit.width,
            height=hit.height,
            engine=engine,
            engines=[engine],
            band=band,
            source_engine_scores={engine: native},
            engine_texts={engine: text},
        )

    def add(
        self,
        hit: SphereOCRResult,
        *,
        band: str,
        engine_native_confidence: Optional[float] = None,
        florence_wide_seed: bool = False,
    ) -> None:
        """Add or merge one sphere detection."""
        if not passes_quality_gate(hit.text):
            return
        if not all(
            math.isfinite(v)
            for v in (hit.yaw, hit.pitch, hit.width, hit.height, hit.confidence)
        ):
            return

        max_dim = max(abs(hit.width), abs(hit.height))
        if max_dim < self.drop_max_dim_deg and florence_wide_seed:
            return

        engine = hit.engine or "UNKNOWN"
        native = (
            float(engine_native_confidence)
            if engine_native_confidence is not None
            else float(hit.confidence)
        )

        # Gate non-Florence engines on real confidence when available
        if not engine.startswith("FLORENCE") and native < 0.5:
            return

        containers = [
            idx for idx, item in enumerate(self._items) if self._contains(item, hit)
        ]
        if containers:
            idx = max(containers, key=lambda i: _box_area(self._items[i].width, self._items[i].height))
            self._absorb(self._items[idx], hit, engine, native)
            return

        contained = [
            idx for idx, item in enumerate(self._items) if self._hit_contains(hit, item)
        ]
        if contained:
            fresh = self._new_item(hit, band, engine, native, florence_wide_seed, max_dim)
            if fresh is None:
                return
            for idx in contained:
                inner = self._items[idx]
                fresh.confidence = min(1.0, fresh.confidence + self._engine_boost(inner.engine))
                for name in inner.engines:
                    if name not in fresh.engines:
                        fresh.engines.append(name)
                fresh.source_engine_scores.update(inner.source_engine_scores)
                fresh.engine_texts.update(inner.engine_texts)
            for idx in sorted(contained, reverse=True):
                del self._items[idx]
            self._items.append(fresh)
            return

        merge_idx = self._find_merge_index(hit)
        if merge_idx is None:
            fresh = self._new_item(hit, band, engine, native, florence_wide_seed, max_dim)
            if fresh is not None:
                self._items.append(fresh)
            return

        self._absorb(self._items[merge_idx], hit, engine, native)
        if self._items[merge_idx].band is None:
            self._items[merge_idx].band = band

    def _choose_text(self, item: StackedDetection) -> tuple:
        """Prefer a detector line over Florence's longer generated sentence."""
        detectors = []
        for name, text in item.engine_texts.items():
            if name.startswith("FLORENCE") or not text:
                continue
            detectors.append((item.source_engine_scores.get(name, 0.0), len(text), name, text))
        if detectors:
            _score, _length, name, text = max(detectors)
            return text, name
        for name, text in item.engine_texts.items():
            if text:
                return text, name
        return item.text, item.engine

    def _keep(self, item: StackedDetection, text: str) -> bool:
        """Drop lone scraps: one character, a short token, or a weak single engine."""
        stripped = text.strip()
        if len(stripped) <= 1:
            return False
        detectors = [name for name in item.engines if not name.startswith("FLORENCE")]
        if len(item.engines) >= 2 and detectors:
            return True
        score = max(item.source_engine_scores.values(), default=0.0)
        if len(stripped) <= 3:
            return False
        if len(detectors) == 0 and len(stripped) > 80:
            return False
        if score < 0.85 and len(stripped) < 12:
            return False
        return True

    def results(self) -> List[SphereOCRResult]:
        out: List[SphereOCRResult] = []
        for item in self._items:
            text, engine = self._choose_text(item)
            if not self._keep(item, text):
                continue
            item.text = text
            item.engine = engine
            out.append(item.to_sphere())
        return out

    def __len__(self) -> int:
        return len(self._items)
