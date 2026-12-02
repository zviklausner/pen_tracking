"""Estimate image scale (mm per pixel) from known reference balls on the table."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# Physical diameters measured by the user (mm).
BALL_DIAMETERS_MM: dict[str, float] = {
    "yellow": 15.92,
    "purple": 16.22,
    "green": 15.96,
}

# HSV ranges (OpenCV H: 0-179) tuned for the colored reference balls.
_BALL_HSV: dict[str, tuple[tuple[int, int, int], tuple[int, int, int]]] = {
    "purple": ((120, 40, 40), (160, 255, 255)),
    "green": ((35, 40, 40), (95, 255, 255)),
    "yellow": ((8, 50, 70), (35, 255, 255)),
}


@dataclass(frozen=True)
class BallDetection:
    name: str
    center: tuple[float, float]
    diameter_px: float
    diameter_mm: float

    @property
    def mm_per_px(self) -> float:
        return self.diameter_mm / max(self.diameter_px, 1e-6)


@dataclass(frozen=True)
class ScaleEstimate:
    mm_per_px: float
    balls: tuple[BallDetection, ...]

    @property
    def px_per_mm(self) -> float:
        return 1.0 / self.mm_per_px


def detect_reference_balls(frame_bgr) -> list[BallDetection]:
    """Find the known colored balls and return their pixel diameters."""
    height, width = frame_bgr.shape[:2]
    # Work at a stable height so area thresholds stay meaningful.
    scale = min(1.0, 960.0 / height)
    if scale < 1.0:
        small = cv2.resize(
            frame_bgr,
            (int(round(width * scale)), int(round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        small = frame_bgr
        scale = 1.0
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    min_area = 40.0 * (small.shape[0] / 960.0) ** 2
    found: list[BallDetection] = []

    for name, (lo, hi) in _BALL_HSV.items():
        mask = cv2.inRange(hsv, np.array(lo), np.array(hi))
        if name == "yellow":
            # Gold can sit near hue wrap; keep a small extra low-H band.
            mask = cv2.bitwise_or(
                mask, cv2.inRange(hsv, np.array((0, 50, 70)), np.array((8, 255, 255)))
            )
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best: tuple[float, float, float, float] | None = None
        for contour in contours:
            area = float(cv2.contourArea(contour))
            if area < min_area:
                continue
            (cx, cy), radius = cv2.minEnclosingCircle(contour)
            if radius < 3:
                continue
            circularity = area / (np.pi * radius * radius + 1e-6)
            if circularity < 0.55:
                continue
            if best is None or area > best[0]:
                best = (area, float(cx), float(cy), float(radius))
        if best is None:
            continue
        _, cx, cy, radius = best
        diameter_px = (2.0 * radius) / scale
        found.append(
            BallDetection(
                name=name,
                center=(cx / scale, cy / scale),
                diameter_px=diameter_px,
                diameter_mm=BALL_DIAMETERS_MM[name],
            )
        )
    return found


def estimate_scale(frame_bgr) -> ScaleEstimate | None:
    """Robust mm/px from visible balls (median; drop far outliers)."""
    balls = detect_reference_balls(frame_bgr)
    if not balls:
        return None
    values = np.array([ball.mm_per_px for ball in balls], dtype=np.float64)
    median = float(np.median(values))
    kept = [ball for ball in balls if abs(ball.mm_per_px - median) <= 0.25 * median]
    if not kept:
        kept = list(balls)
    mm_per_px = float(np.median([ball.mm_per_px for ball in kept]))
    return ScaleEstimate(mm_per_px=mm_per_px, balls=tuple(kept))
