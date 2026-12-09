"""Merge overlapping sphere OCR hits into one vote per model."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from ..ocr.models import SphereOCRResult

# Band w gives Florence a fixed 0.5. Paddle and Rapid on w are divided by 4
# so the three shares are equal. On m, s, and xs every model is divided by 3.
# A model that missed is 0.
W_FLORENCE = 0.5
W_DIVISOR = 4.0
OTHER_DIVISOR = 3.0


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


def _family(engine: str) -> str:
    if engine.startswith("FLORENCE"):
        return "florence"
    if engine.startswith("PADDLE"):
        return "paddle"
    if engine.startswith("RAPID"):
        return "rapid"
    return engine


def passes_quality_gate(text: str) -> bool:
    """Drop empty text and a single non-ASCII character."""
    raw = (text or "").strip()
    if not raw:
        return False
    if len(raw) == 1 and ord(raw) > 127:
        return False
    return True


@dataclass
class _Vote:
    """Running mean of one model's contributions on a merged region."""

    total: float = 0.0
    count: int = 0

    def add(self, value: float) -> None:
        self.total += value
        self.count += 1

    def mean(self) -> float:
        return self.total / self.count

    def absorb(self, other: "_Vote") -> None:
        self.total += other.total
        self.count += other.count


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
    votes: Dict[str, Dict[str, _Vote]] = field(default_factory=dict)
    _score_counts: dict = field(default_factory=dict)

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
        result.engines = list(self.engines)  # type: ignore[attr-defined]
        result.band = self.band  # type: ignore[attr-defined]
        result.source_engine_scores = dict(self.source_engine_scores)  # type: ignore[attr-defined]
        return result


class ConfidenceStacker:
    """One region, one vote per model. Overlapping votes are averaged."""

    def __init__(self, merge_intersection_ratio: float = 0.25) -> None:
        self.merge_intersection_ratio = merge_intersection_ratio
        self._items: List[StackedDetection] = []

    def _intersection_ratio(
        self, a: StackedDetection, b: SphereOCRResult
    ) -> Optional[float]:
        """Axis-aligned yaw/pitch overlap over the smaller box."""
        area_a = abs(a.width) * abs(a.height)
        area_b = abs(b.width) * abs(b.height)
        if area_a <= 0.0 or area_b <= 0.0:
            return None
        denom = min(area_a, area_b)
        best = 0.0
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

    def _note_score(self, item: StackedDetection, engine: str, native: float) -> None:
        count = item._score_counts.get(engine, 0)
        if count == 0:
            item.source_engine_scores[engine] = native
        else:
            previous = item.source_engine_scores.get(engine, 0.0)
            item.source_engine_scores[engine] = (previous * count + native) / (count + 1)
        item._score_counts[engine] = count + 1

    def _cast(self, item: StackedDetection, engine: str, band: str, native: float) -> None:
        family = _family(engine)
        by_band = item.votes.setdefault(family, {})
        vote = by_band.get(band)
        if vote is None:
            vote = _Vote()
            by_band[band] = vote
        # Same model on the same band: average the native scores into one vote.
        vote.add(1.0 if family == "florence" else native)
        if engine not in item.engines:
            item.engines.append(engine)
        self._note_score(item, engine, native)

    def _family_term(self, family: str, by_band: Dict[str, _Vote]) -> float:
        """One model, one term. Hits on several bands are averaged, not added."""
        parts: List[float] = []
        for band, vote in by_band.items():
            if vote.count == 0:
                continue
            if band == "w":
                parts.append(W_FLORENCE if family == "florence" else vote.mean() / W_DIVISOR)
            else:
                value = 1.0 if family == "florence" else vote.mean()
                parts.append(value / OTHER_DIVISOR)
        if not parts:
            return 0.0
        return sum(parts) / len(parts)

    def _recompute(self, item: StackedDetection) -> None:
        item.confidence = (
            self._family_term("florence", item.votes.get("florence", {}))
            + self._family_term("paddle", item.votes.get("paddle", {}))
            + self._family_term("rapid", item.votes.get("rapid", {}))
        )

    def _absorb_item(self, item: StackedDetection, other: StackedDetection) -> None:
        for family, by_band in other.votes.items():
            dest = item.votes.setdefault(family, {})
            for band, vote in by_band.items():
                existing = dest.get(band)
                if existing is None:
                    dest[band] = _Vote(vote.total, vote.count)
                else:
                    existing.absorb(vote)
        for name in other.engines:
            if name not in item.engines:
                item.engines.append(name)
        for engine, score in other.source_engine_scores.items():
            count = other._score_counts.get(engine, 1)
            for _ in range(count):
                self._note_score(item, engine, score)
        item.engine_texts.update(other.engine_texts)
        self._recompute(item)

    def _absorb_hit(
        self, item: StackedDetection, hit: SphereOCRResult, engine: str, band: str, native: float
    ) -> None:
        self._cast(item, engine, band, native)
        self._note_text(item, engine, hit.text)
        self._recompute(item)
        if _box_area(hit.width, hit.height) > _box_area(item.width, item.height):
            item.yaw = hit.yaw
            item.pitch = hit.pitch
            item.width = hit.width
            item.height = hit.height
        if item.band is None:
            item.band = band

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

    def _new_item(
        self,
        hit: SphereOCRResult,
        band: str,
        engine: str,
        native: float,
    ) -> StackedDetection:
        text = (hit.text or "").strip()
        item = StackedDetection(
            text=text,
            confidence=0.0,
            yaw=hit.yaw,
            pitch=hit.pitch,
            width=hit.width,
            height=hit.height,
            engine=engine,
            band=band,
            engine_texts={engine: text},
        )
        self._cast(item, engine, band, native)
        self._recompute(item)
        return item

    def add(
        self,
        hit: SphereOCRResult,
        *,
        band: str,
        engine_native_confidence: Optional[float] = None,
    ) -> None:
        """Add one sphere detection, averaging confidence when boxes overlap."""
        if not passes_quality_gate(hit.text):
            return
        if not all(
            math.isfinite(v)
            for v in (hit.yaw, hit.pitch, hit.width, hit.height, hit.confidence)
        ):
            return

        engine = hit.engine or "UNKNOWN"
        native = (
            float(engine_native_confidence)
            if engine_native_confidence is not None
            else float(hit.confidence)
        )

        containers = [
            idx for idx, item in enumerate(self._items) if self._contains(item, hit)
        ]
        if containers:
            idx = max(containers, key=lambda i: _box_area(self._items[i].width, self._items[i].height))
            self._absorb_hit(self._items[idx], hit, engine, band, native)
            return

        contained = [
            idx for idx, item in enumerate(self._items) if self._hit_contains(hit, item)
        ]
        if contained:
            fresh = self._new_item(hit, band, engine, native)
            for idx in contained:
                self._absorb_item(fresh, self._items[idx])
            for idx in sorted(contained, reverse=True):
                del self._items[idx]
            self._items.append(fresh)
            return

        merge_idx = self._find_merge_index(hit)
        if merge_idx is None:
            self._items.append(self._new_item(hit, band, engine, native))
            return

        self._absorb_hit(self._items[merge_idx], hit, engine, band, native)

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

    def results(self) -> List[SphereOCRResult]:
        out: List[SphereOCRResult] = []
        for item in self._items:
            text, engine = self._choose_text(item)
            item.text = text
            item.engine = engine
            out.append(item.to_sphere())
        return out

    def __len__(self) -> int:
        return len(self._items)
