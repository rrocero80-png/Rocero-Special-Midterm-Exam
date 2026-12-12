"""Turns a predicted hourly rental count into a Low / Moderate / High recommendation.

The thresholds are NOT official operational standards. They are data-derived
planning aids: the 25th and 75th percentile of hourly demand in the TRAINING data.
"""
from __future__ import annotations

import numpy as np

LEVELS = ("Low", "Moderate", "High")

ACTIONS = {
    "Low": "Demand is below the typical hour. Consider keeping fewer bikes in this "
           "area/time slot and using the slack for maintenance or rebalancing.",
    "Moderate": "Demand is in the typical range. Maintain the normal fleet allocation "
                "and monitor.",
    "High": "Demand is above the typical hour. Consider pre-positioning extra bikes, "
            "scheduling rebalancing crews, and checking station capacity.",
}


def thresholds_from_training(y_train) -> dict:
    """Low < P25 <= Moderate < P75 <= High  (computed on training target only)."""
    return {
        "low_max": int(round(float(np.percentile(y_train, 25)))),
        "high_min": int(round(float(np.percentile(y_train, 75)))),
    }


def display_count(raw_prediction: float) -> int:
    """Round to a whole bike count and never show a negative number."""
    return max(0, int(round(float(raw_prediction))))


def classify(count: float, thresholds: dict) -> str:
    if count < thresholds["low_max"]:
        return "Low"
    if count >= thresholds["high_min"]:
        return "High"
    return "Moderate"
