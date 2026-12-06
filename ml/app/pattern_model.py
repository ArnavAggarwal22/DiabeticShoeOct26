"""Sensor-pattern analysis with the Southampton-trained model (KMeans + Isolation Forest).

The model (trained in Google Colab, shipped as ml/models/southampton.joblib) is a dict:
    {"scaler": StandardScaler, "kmeans": KMeans(2), "isolation_forest": IsolationForest,
     "feature_columns": [41 names like "L_Force_Calc_Max", "R_Temp_1stMet_Mean", ...]}

One bilateral session (left log + right log) becomes ONE row of 41 statistics (Mean / Std / Min /
Max / Range of each sensor over the whole recording), exactly the layout the model was trained on.
Like the original predict.py, the result is a pattern check, not an ulcer prediction:
    cluster -> which of the 2 learned sensor-pattern groups the session resembles
    anomaly -> whether the session looks unlike the training sessions (Isolation Forest)

Sensor mapping and unit calibration live in ml/models/southampton_config.json and can be
overridden at deploy time with the SOUTHAMPTON_CONFIG environment variable (JSON).
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from . import config
from .parsing import ParsedLog
from .safe_pickle import safe_load

log = logging.getLogger("smartsole")

CONFIG_PATH = Path(os.getenv("PATTERN_MODEL_CONFIG", config.BASE_DIR / "models" / "southampton_config.json"))
_FEATURE = re.compile(r"^(L|R)_(Temp|Force)_([A-Za-z0-9]+)_(Mean|Std|Min|Max|Range)$")

SENSOR_NAMES = {"Calc": "heel", "1stMet": "1st metatarsal head", "5thMet": "5th metatarsal head",
                "GT": "great toe"}
STAT_NAMES = {"Mean": "average", "Std": "variability", "Min": "minimum", "Max": "peak", "Range": "range"}
SIDE_NAMES = {"L": "Left", "R": "Right"}

_lock = threading.Lock()
_cache: dict[str, dict] = {}  # model file name -> loaded model


class PatternModelError(RuntimeError):
    pass


def feature_label(name: str) -> str:
    m = _FEATURE.match(name)
    if not m:
        return name
    side, kind, site, stat = m.groups()
    what = "temperature" if kind == "Temp" else "force"
    return f"{SIDE_NAMES[side]} {SENSOR_NAMES.get(site, site)} {what} ({STAT_NAMES[stat]})"


def load_config() -> dict:
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    override = os.getenv("SOUTHAMPTON_CONFIG")
    if override:
        try:
            for k, v in json.loads(override).items():
                cfg[k] = {**cfg[k], **v} if isinstance(v, dict) and isinstance(cfg.get(k), dict) else v
        except (json.JSONDecodeError, AttributeError) as e:
            log.error("Ignoring invalid SOUTHAMPTON_CONFIG: %s", e)
    return cfg


def _describe_clusters(km, scaler, cols: list[str]) -> list[dict]:
    centers = km.cluster_centers_  # standardised units
    out = []
    for k in range(len(centers)):
        others = np.delete(centers, k, axis=0).mean(axis=0)
        diff = centers[k] - others
        traits: dict[tuple, list[str]] = {}
        for i in np.argsort(-np.abs(diff))[:8]:  # group the strongest differences by sensor
            side, kind, site, stat = _FEATURE.match(cols[i]).groups()
            what = f"{SIDE_NAMES[side].lower()} {'temperature' if kind == 'Temp' else SENSOR_NAMES.get(site, site) + ' force'}"
            traits.setdefault(("higher" if diff[i] > 0 else "lower", what), []).append(STAT_NAMES[stat])
            if len(traits) > 2:
                break
        parts = [f"{direction} {what} ({', '.join(stats)})" for (direction, what), stats in list(traits.items())[:2]]
        out.append({"cluster": k, "size": int(np.sum(km.labels_ == k)) if hasattr(km, "labels_") else None,
                    "summary": f"Group {k}: " + " and ".join(parts) + " than the other group."})
    return out


ACTIVITIES = ("sitting", "standing", "walking")


def resolve_model_file(activity: str | None) -> tuple[str, bool]:
    """(model file, is_activity_specific). A per-activity file listed under `activity_models` in the
    config is used when it exists; otherwise the general model (`model_file`)."""
    cfg = load_config()
    specific = (cfg.get("activity_models") or {}).get(activity) if activity else None
    if specific and (CONFIG_PATH.parent / specific).exists():
        return specific, True
    if specific:
        log.warning("Activity model %s for '%s' not found; using the general model.", specific, activity)
    return os.getenv("PATTERN_MODEL_PATH") or cfg["model_file"], False


def load(activity: str | None = None) -> dict:
    """Load (and cache) the pattern model for an activity, falling back to the general model."""
    name, specific = resolve_model_file(activity)
    with _lock:
        if name in _cache:
            return {**_cache[name], "activity": activity, "activity_specific": specific}
        cfg = load_config()
        path = Path(name) if os.path.isabs(name) else CONFIG_PATH.parent / name
        if not path.exists():
            raise PatternModelError(f"Pattern model file not found: {path.name}")
        obj = safe_load(path)
        missing = {"scaler", "kmeans", "isolation_forest", "feature_columns"} - set(obj)
        if missing:
            raise PatternModelError(f"Pattern model is missing: {', '.join(sorted(missing))}")
        cols = list(obj["feature_columns"])
        bad = [c for c in cols if not _FEATURE.match(c)]
        if bad:
            raise PatternModelError(f"Unrecognised feature names in pattern model: {bad[:5]}")
        sc = obj["scaler"]
        entry = {
            **obj,
            "file": path.name,
            "feature_columns": cols,
            "config": cfg,
            "train_mean": dict(zip(cols, map(float, sc.mean_))),
            "train_std": dict(zip(cols, map(float, sc.scale_))),
            "clusters": _describe_clusters(obj["kmeans"], sc, cols),
            "threshold": float(-obj["isolation_forest"].offset_) * 100,
            "trained_with": getattr(sc, "_sklearn_version", cfg.get("trained_with_sklearn")),
        }
        _cache[name] = entry
        log.info("Loaded pattern model %s (%d features, trained with scikit-learn %s, running %s).",
                 path.name, len(cols), entry["trained_with"], sklearn.__version__)
        return {**entry, "activity": activity, "activity_specific": specific}


def reload() -> None:
    with _lock:
        _cache.clear()


# --- features ------------------------------------------------------------------------------

def _series(log_: ParsedLog, kind: str, site: str, cfg: dict) -> tuple[np.ndarray | None, str | None]:
    """Calibrated series for one sensor, or (None, reason) when it cannot be provided."""
    df = log_.df
    if kind == "Force":
        zone = cfg["force_sensors"].get(site)
        if zone not in df or df[zone].isna().all():
            return None, f"no {zone or site} pressure sensor"
        unit = log_.quality.get("pressure_unit", "adc")
        cal = cfg["force_calibration"].get(unit, {"scale": 1.0, "offset": 0.0})
        return df[zone].to_numpy(float) * cal.get("scale", 1.0) + cal.get("offset", 0.0), None
    tcfg = cfg["temperature"]
    source = tcfg.get("source", "none")
    if source == "none":
        return None, "temperature is turned off in calibration settings"
    if source == "skin_minus_ambient":
        values = df["skin_temp"] - df["ir_ambient"]
    else:
        values = df.get({"skin": "skin_temp", "shoe": "shoe_temp", "temp": "temp"}.get(source, "temp"))
    if values is None or values.isna().all():
        return None, "temperature not recorded by this shoe"
    return values.to_numpy(float) * tcfg.get("scale", 1.0) + tcfg.get("offset", 0.0), None


def _stats(x: np.ndarray, ddof: int) -> dict[str, float]:
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {}
    mn, mx = float(x.min()), float(x.max())
    return {"Mean": float(x.mean()), "Std": float(x.std(ddof=ddof)) if len(x) > ddof else float("nan"),
            "Min": mn, "Max": mx, "Range": mx - mn}


def build_features(left: ParsedLog, right: ParsedLog, model: dict | None = None) -> tuple[dict, dict]:
    """Return ({feature: value or NaN}, {feature: reason it is missing})."""
    model = model or load()
    cfg = model["config"]
    ddof = int(cfg.get("std_ddof", 1))
    logs = {"L": left, "R": right}
    cache: dict[tuple, tuple] = {}
    values, missing = {}, {}
    for col in model["feature_columns"]:
        side, kind, site, stat = _FEATURE.match(col).groups()
        key = (side, kind, site)
        if key not in cache:
            series, reason = _series(logs[side], kind, site, cfg)
            cache[key] = (_stats(series, ddof) if series is not None else {}, reason)
        stats, reason = cache[key]
        v = stats.get(stat, float("nan"))
        values[col] = v
        if not math.isfinite(v):
            missing[col] = reason or "not enough readings"
    return values, missing


# --- prediction ----------------------------------------------------------------------------

def _round(v, nd=3):
    return None if v is None or not math.isfinite(v) else round(float(v), nd)


def analyse(left: ParsedLog, right: ParsedLog, activity: str | None = None) -> dict:
    m = load(activity)
    cols = m["feature_columns"]
    values, missing = build_features(left, right, m)

    x = np.array([values[c] for c in cols], dtype=float)
    fill = ~np.isfinite(x)
    x[fill] = m["scaler"].mean_[fill]  # missing -> training average (neutral after scaling)
    z = m["scaler"].transform(pd.DataFrame([x], columns=cols))

    cluster = int(m["kmeans"].predict(z)[0])
    distances = m["kmeans"].transform(z)[0]
    is_anomaly = int(m["isolation_forest"].predict(z)[0]) == -1
    raw_score = float(-m["isolation_forest"].score_samples(z)[0])  # 0..1; above the threshold = anomaly
    index = round(raw_score * 100, 1)

    zrow = z[0]
    order = [i for i in np.argsort(-np.abs(zrow)) if not fill[i]]
    deviations = [{
        "feature": cols[i], "label": feature_label(cols[i]), "value": _round(values[cols[i]]),
        "trainingMean": _round(m["train_mean"][cols[i]]), "z": _round(zrow[i], 2),
    } for i in order[:6]]

    # Group the missing features into readable reasons.
    groups: dict[str, list[str]] = {}
    for col, reason in missing.items():
        side, kind, site, _ = _FEATURE.match(col).groups()
        what = f"{SIDE_NAMES[side]} {'temperature' if kind == 'Temp' else SENSOR_NAMES.get(site, site) + ' force'}"
        groups.setdefault(f"{what}: {reason}", []).append(col)
    unavailable = [{"reason": k, "features": len(v)} for k, v in groups.items()]

    cfg = m["config"]
    return {
        "model": {"name": cfg.get("name"), "description": cfg.get("description"), "features": len(cols),
                  "trainedWithSklearn": m["trained_with"], "runningSklearn": sklearn.__version__,
                  "calibrationConfirmed": bool(cfg.get("calibration_confirmed")),
                  "forceUnit": cfg["force_calibration"].get("unit", "N")},
        "sensorPattern": "Anomaly" if is_anomaly else "Normal",
        "isAnomaly": is_anomaly,
        "anomalyIndex": index,
        "anomalyThreshold": round(m["threshold"], 1),
        "cluster": cluster,
        "clusterSummary": m["clusters"][cluster]["summary"],
        "clusterDistances": [_round(d, 2) for d in distances],
        "topDeviations": deviations,
        "featuresUsed": int((~fill).sum()),
        "featuresImputed": int(fill.sum()),
        "unavailable": unavailable,
        "is_future_ulcer_prediction": False,
        "activity": activity,
        "activityModel": {
            "file": m["file"], "specific": m["activity_specific"],
            "note": (f"{activity}-specific model" if m["activity_specific"] else
                     (f"general model (no {activity}-specific model added yet)" if activity else "general model")),
        },
    }


def adc_to_kpa(values):
    """Raw FSR ADC -> pressure in kPa (force from the ADC calibration / FSR sensing area).

    The trainable risk classifier works in kPa (like the legacy firmware), so terminal-log ADC
    values are converted with the same calibration file the pattern model uses."""
    cfg = load()["config"]
    cal = cfg["force_calibration"]["adc"]
    area_mm2 = float(cfg.get("fsr_area_mm2", 170))
    newtons = values * cal.get("scale", 1.0) + cal.get("offset", 0.0)
    return (newtons * 1000.0 / area_mm2).clip(lower=0) if hasattr(newtons, "clip") else max(0.0, newtons * 1000.0 / area_mm2)


def zone_peaks(log_: ParsedLog, side: str) -> dict:
    """Calibrated peak force per zone + how it compares with the training sessions (z-score)."""
    m = load()
    cfg = m["config"]
    out = {}
    for site, zone in cfg["force_sensors"].items():
        series, _ = _series(log_, "Force", site, cfg)
        col = f"{side}_Force_{site}_Max"
        if series is None or not np.isfinite(series).any():
            out[zone] = None
            continue
        peak = float(np.nanmax(series))
        mean, std = m["train_mean"].get(col), m["train_std"].get(col)
        out[zone] = {"peak": round(peak, 2), "average": round(float(np.nanmean(series)), 2),
                     "z": round((peak - mean) / std, 2) if mean is not None and std else None,
                     "site": SENSOR_NAMES.get(site, site)}
    return out


def info() -> dict:
    m = load()
    return {
        "name": m["config"].get("name"), "description": m["config"].get("description"),
        "features": [{"name": c, "label": feature_label(c), "trainingMean": _round(m["train_mean"][c]),
                      "trainingStd": _round(m["train_std"][c])} for c in m["feature_columns"]],
        "clusters": m["clusters"], "anomalyThreshold": round(m["threshold"], 1),
        "trainedWithSklearn": m["trained_with"], "runningSklearn": sklearn.__version__,
        "config": m["config"],
    }
