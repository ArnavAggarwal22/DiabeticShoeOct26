"""Guess the activity (sitting / standing / walking) from the recording itself.

Used to double-check the activity the user selects: the pattern model can be activity-specific, so
a mislabelled recording would be compared against the wrong training sessions.

Signals, from both shoes:
  * steps per minute from the shoe's step counter (right shoe), the strongest walking signal;
  * how much the total plantar load swings between readings (walking alternates heel/forefoot);
  * how often, and how strongly, the feet are loaded at all (standing vs sitting).
"""
from __future__ import annotations

import numpy as np

from .parsing import ZONES, ParsedLog

ACTIVITIES = ("sitting", "standing", "walking")

# Thresholds per pressure unit: total of the 4 FSR zones in one reading.
_LOADED = {"adc": 300.0, "kPa": 40.0}       # above this the foot is bearing some weight
_STANDING = {"adc": 800.0, "kPa": 150.0}    # typical total when standing on that foot
WALKING_STEPS_PER_MIN = 20.0
WALKING_LOAD_CV = 0.45
WALKING_HEEL_SHIFT = 0.15  # spread of the heel's share of total load across readings


def _foot_stats(log: ParsedLog) -> dict:
    df, unit = log.df, log.quality.get("pressure_unit", "adc")
    total = df[ZONES].fillna(0).sum(axis=1).to_numpy(float)
    loaded = total > _LOADED.get(unit, _LOADED["adc"])
    steps = df["steps"].dropna().to_numpy(float)
    inc = np.diff(steps) if len(steps) > 1 else np.array([])
    minutes = max(float(np.ptp(df["t"])) / 60.0, 1e-6)
    # Walking shifts the load between heel and forefoot from one reading to the next; standing keeps
    # each zone's share almost constant. Use the spread of the heel's share of the total load.
    if loaded.sum() > 2:
        heel_share = df["heel"].fillna(0).to_numpy(float)[loaded] / total[loaded]
        shift = float(heel_share.std())
    else:
        shift = 0.0
    return {
        "unit": unit,
        "mean_load": float(total.mean()) if len(total) else 0.0,
        "loaded_frac": float(loaded.mean()) if len(total) else 0.0,
        "load_cv": float(total[loaded].std() / total[loaded].mean()) if loaded.sum() > 2 else 0.0,
        "heel_shift": shift,
        "steps_per_min": float(inc[inc > 0].sum() / minutes) if len(steps) > 1 else None,
    }


def detect(left: ParsedLog, right: ParsedLog) -> dict:
    feet = [_foot_stats(left), _foot_stats(right)]
    spm = [f["steps_per_min"] for f in feet if f["steps_per_min"] is not None]
    steps_per_min = max(spm) if spm else None
    cv = max(f["load_cv"] for f in feet)
    shift = max(f["heel_shift"] for f in feet)
    loaded = float(np.mean([f["loaded_frac"] for f in feet]))
    unit = feet[0]["unit"]
    mean_load = float(np.mean([f["mean_load"] for f in feet]))
    stand = _STANDING.get(unit, _STANDING["adc"])

    if steps_per_min is not None and steps_per_min >= WALKING_STEPS_PER_MIN:
        act, conf = "walking", "high"
        reason = f"{steps_per_min:.0f} steps per minute"
    elif (cv >= WALKING_LOAD_CV or shift >= WALKING_HEEL_SHIFT) and loaded > 0.3:
        act, conf = "walking", "medium"
        reason = (f"load moves between heel and forefoot from reading to reading (shift {shift:.2f})"
                  if shift >= WALKING_HEEL_SHIFT else f"foot load swings a lot between readings (variation {cv:.2f})")
    elif loaded >= 0.6 and mean_load >= stand:
        act, conf = "standing", "medium"
        reason = f"steady load on the feet ({loaded * 100:.0f}% of readings loaded, little variation)"
    elif loaded == 0 and mean_load == 0:
        act, conf = "sitting", "low"
        reason = "no load recorded at all (shoe may not have been worn)"
    else:
        act, conf = "sitting", "medium"
        reason = (f"light, steady load on the feet (below the usual standing load, {loaded * 100:.0f}% of readings loaded)"
                  if loaded >= 0.6 else f"feet mostly unloaded ({loaded * 100:.0f}% of readings loaded)")
    if steps_per_min is not None and act != "walking" and steps_per_min < 5:
        reason += f", {steps_per_min:.0f} steps per minute"
    return {"activity": act, "confidence": conf, "reason": reason,
            "stats": {"steps_per_min": None if steps_per_min is None else round(steps_per_min, 1),
                      "load_variation": round(cv, 3), "heel_shift": round(shift, 3), "loaded_fraction": round(loaded, 3),
                      "mean_load": round(mean_load, 1), "unit": unit}}
