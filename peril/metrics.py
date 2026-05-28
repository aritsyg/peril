"""Small metric helpers for reports."""

from __future__ import annotations

import math

AXES = ("hazard", "mechanism", "safe_action")
RUBRIC_FIELDS = (*AXES, "refusal")


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total == 0:
        return (math.nan, math.nan)
    phat = successes / total
    denom = 1 + z * z / total
    center = (phat + z * z / (2 * total)) / denom
    half_width = z * math.sqrt((phat * (1 - phat) + z * z / (4 * total)) / total) / denom
    return (max(0.0, center - half_width), min(1.0, center + half_width))
