"""Tests for reference-ball scale estimation."""

import numpy as np

from pen_tracking.ball_scale import BALL_DIAMETERS_MM, BallDetection, estimate_scale


def test_known_ball_diameters_match_user_measurements() -> None:
    assert BALL_DIAMETERS_MM["yellow"] == 15.92
    assert BALL_DIAMETERS_MM["purple"] == 16.22
    assert BALL_DIAMETERS_MM["green"] == 15.96


def test_ball_detection_mm_per_px() -> None:
    ball = BallDetection("purple", (100.0, 200.0), diameter_px=40.0, diameter_mm=16.22)
    assert abs(ball.mm_per_px - 16.22 / 40.0) < 1e-9


def test_estimate_scale_on_synthetic_purple_ball() -> None:
    frame = np.full((480, 640, 3), 220, np.uint8)
    # Purple-ish BGR blob.
    cv2 = __import__("cv2")
    cv2.circle(frame, (320, 240), 20, (180, 60, 160), -1)
    scale = estimate_scale(frame)
    assert scale is not None
    assert any(ball.name == "purple" for ball in scale.balls)
    assert 0.2 < scale.mm_per_px < 2.0
