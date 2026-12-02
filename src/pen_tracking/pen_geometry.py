"""Physical pen measurements (mm) for scale-aware tracking."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PenSpec:
    """Measured geometry of a physical pen/pencil."""

    name: str
    length_mm: float
    cone_length_mm: float
    diameter_top_mm: float
    diameter_bottom_mm: float
    eraser_diameter_mm: float | None = None

    @property
    def diameter_mm(self) -> float:
        return 0.5 * (self.diameter_top_mm + self.diameter_bottom_mm)

    @property
    def shaft_length_mm(self) -> float:
        return max(0.0, self.length_mm - self.cone_length_mm)


# User-measured pens.
BLACK_PEN = PenSpec(
    name="black",
    length_mm=177.0,
    cone_length_mm=12.15,
    diameter_top_mm=8.20,
    diameter_bottom_mm=8.09,
)

GRAY_PEN = PenSpec(
    name="gray",
    length_mm=142.16,
    cone_length_mm=13.8,
    diameter_top_mm=7.44,
    diameter_bottom_mm=7.33,
    eraser_diameter_mm=6.16,
)

PEN_SPECS: dict[str, PenSpec] = {
    BLACK_PEN.name: BLACK_PEN,
    GRAY_PEN.name: GRAY_PEN,
}

# Default for the metallic / relative-shaft path (silver-gray pen in recent videos).
DEFAULT_PEN = GRAY_PEN
