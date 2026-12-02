"""Tests for measured pen geometry."""

from pen_tracking.pen_geometry import BLACK_PEN, GRAY_PEN, PEN_SPECS


def test_black_pen_measurements() -> None:
    assert BLACK_PEN.length_mm == 177.0
    assert BLACK_PEN.cone_length_mm == 12.15
    assert BLACK_PEN.diameter_top_mm == 8.20
    assert BLACK_PEN.diameter_bottom_mm == 8.09
    assert abs(BLACK_PEN.diameter_mm - 8.145) < 1e-9


def test_gray_pen_measurements() -> None:
    assert GRAY_PEN.length_mm == 142.16
    assert GRAY_PEN.cone_length_mm == 13.8
    assert GRAY_PEN.diameter_top_mm == 7.44
    assert GRAY_PEN.diameter_bottom_mm == 7.33
    assert GRAY_PEN.eraser_diameter_mm == 6.16
    assert abs(GRAY_PEN.diameter_mm - 7.385) < 1e-9


def test_pen_specs_registry() -> None:
    assert set(PEN_SPECS) == {"black", "gray"}
