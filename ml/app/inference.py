"""Prediction: raw logs -> features -> active model -> per-foot risk, drivers and safety flags."""
from __future__ import annotations

import math
import threading
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import activity as activity_mod
from . import ai_analysis
from . import pattern_model, storage
from .features import FEATURE_VERSION, HIGH_PRESSURE_KPA, session_features
from .parsing import SensorParseError, parse_sensor_csv
from .schema import LABEL_SEVERITY, LABELS, ZONES

_lock = threading.Lock()
_cache: dict[str, dict] = {}

ZONE_NAMES = {"toe": "toe (hallux)", "met": "metatarsal heads", "heel": "heel", "mid": "5th metatarsal (outer forefoot)"}


def feature_label(name: str) -> str:
    """Human-readable feature description for explanations / importance charts."""
    fixed = {
        "p_peak_p95": "Peak plantar pressure (95th pct)",
        "p_peak_p95_per_kg": "Peak pressure per kg body weight",
        "p_forefoot_heel_ratio": "Forefoot-to-heel load ratio",
        "p_total_mean_per_kg": "Total plantar load per kg",
        "p_sustained_frac": "Time under sustained high load",
        "p_peak_zone_pti_per_min": "Pressure-time integral at peak zone",
        "gait_cycles_per_min": "Gait cadence (steps/min)",
        "gait_stance_frac": "Stance (loaded) time fraction",
        "t_mean": "Mean skin temperature", "t_max": "Max skin temperature", "t_std": "Temperature variability",
        "t_range": "Temperature range", "t_slope_per_min": "Temperature trend",
        "rh_mean": "Mean in-shoe humidity", "rh_max": "Max in-shoe humidity",
        "rh_frac_over_75": "Time with humidity > 75%", "rh_slope_per_min": "Humidity trend",
        "rec_duration_s": "Recording length",
        "bi_dT_mean": "Temperature vs. other foot (ΔT)", "bi_abs_dT_mean": "|ΔT| between feet",
        "bi_dT_max_rolling": "Max sustained ΔT vs. other foot", "bi_dT_frac_over_2_2": "Time with ΔT > 2.2 °C",
        "bi_p_peak_asym": "Peak pressure asymmetry", "bi_rh_diff": "Humidity vs. other foot",
        "pt_age": "Age", "pt_sex_male": "Sex", "pt_weight_kg": "Body weight", "pt_bmi": "BMI",
        "pt_diabetes_years": "Diabetes duration", "pt_hba1c": "HbA1c", "pt_neuropathy": "Peripheral neuropathy",
        "pt_pad": "Peripheral artery disease", "pt_deformity": "Foot deformity", "pt_prior_ulcer": "Prior ulcer",
        "pt_prior_amputation": "Prior amputation",
        "rule_prs": "Pressure risk index (rule)", "rule_trs": "Thermal risk index (rule)",
        "rule_mrs": "Moisture risk index (rule)", "rule_tbi": "Tissue breakdown index (rule)",
        "rule_dfu": "Legacy rule-based DFU score", "side_left": "Foot side",
    }
    if name in fixed:
        return fixed[name]
    for z, zn in ZONE_NAMES.items():
        if name.startswith(f"bi_p_{z}"):
            return f"{zn.capitalize()} pressure asymmetry"
        if name.startswith(f"p_{z}_"):
            stat = name[len(f"p_{z}_"):]
            return {
                "mean": f"Mean pressure - {zn}", "p95": f"Peak pressure - {zn}", "max": f"Max pressure - {zn}",
                "std": f"Pressure variability - {zn}", "cv": f"Pressure CV - {zn}",
                "mean_per_kg": f"Pressure per kg - {zn}", "frac_over_200": f"Time > 200 kPa - {zn}",
                "share": f"Load share - {zn}",
            }.get(stat, name)
    return name


class NoModelError(RuntimeError):
    pass


def load_active() -> dict:
    meta = storage.active_model()
    if meta is None:
        raise NoModelError("No active model. Train one from the admin page.")
    with _lock:
        art = _cache.get(meta["version"])
        if art is None:
            path = Path(meta["path"])
            if not path.exists():
                raise NoModelError(f"Model file for {meta['version']} is missing.")
            art = joblib.load(path)
            _cache.clear()
            _cache[meta["version"]] = art
    return {**art, "registry": meta}


def invalidate_cache() -> None:
    with _lock:
        _cache.clear()


def _risk(proba: np.ndarray, classes: list[str]) -> np.ndarray:
    sev = np.array([LABEL_SEVERITY[c] for c in classes])
    return proba @ sev


def _num(v, nd=2):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return None
    return round(float(v), nd)


def _isnum(v) -> bool:
    return v is not None and not (isinstance(v, float) and math.isnan(v))


def _drivers(model, x: pd.DataFrame, classes: list[str], ref: dict, base_risk: float, top: int = 5) -> list[dict]:
    """Local explanation against a typical low-risk foot (training low-risk medians).

    Two-point Shapley approximation, averaged per feature:
      * remove: risk drop when this feature alone is reset to typical (from the patient's foot)
      * add:    risk rise when this feature alone is set to the patient's value (on a typical foot)
    The "add" side keeps explanations meaningful when the model is saturated near 100.
    """
    typical = {c: ref["low_median"].get(c) for c in x.columns}
    cols = [c for c in x.columns if c != "side_left" and _isnum(x.iloc[0][c]) and _isnum(typical[c])]
    if not cols:
        return []
    baseline = x.copy()
    for c in cols:
        baseline.iat[0, baseline.columns.get_loc(c)] = typical[c]

    removed = pd.concat([x] * len(cols), ignore_index=True)
    added = pd.concat([baseline] * len(cols), ignore_index=True)
    for i, c in enumerate(cols):
        j = x.columns.get_loc(c)
        removed.iat[i, j] = typical[c]
        added.iat[i, j] = x.iat[0, j]
    probe = pd.concat([baseline, removed, added], ignore_index=True)
    risks = _risk(_proba_full(model, probe, classes), classes)
    base_low, r_removed, r_added = risks[0], risks[1:1 + len(cols)], risks[1 + len(cols):]

    out = []
    for i, c in enumerate(cols):
        impact = 0.5 * ((base_risk - r_removed[i]) + (r_added[i] - base_low))
        if impact > 0.5:
            out.append({"feature": c, "label": feature_label(c), "value": _num(x.iloc[0][c]),
                        "typical": _num(ref["low_median"].get(c)), "impact": round(float(impact), 1)})
    out.sort(key=lambda d: -d["impact"])
    return out[:top]


def _proba_full(model, X: pd.DataFrame, classes: list[str]) -> np.ndarray:
    p = model.predict_proba(X)
    out = np.zeros((len(X), len(classes)))
    for j, c in enumerate(model.classes_):
        out[:, classes.index(c)] = p[:, j]
    return out


OOD_SIGMA = 4.0  # features further than this from the training mean are clipped and reported


def _clip_to_training(x: pd.DataFrame, ref: dict) -> tuple[pd.DataFrame, list[str]]:
    """Clip each feature to training mean +/- OOD_SIGMA standard deviations.

    A linear model extrapolates arbitrarily far outside its training data (correlated features with
    opposite-sign weights stop cancelling), so values the model never saw are held at the edge of the
    training range. Returns the clipped row and the features that were out of range."""
    x = x.copy()
    out = []
    for c in x.columns:
        v, sd, mu = x.iat[0, x.columns.get_loc(c)], ref["std"].get(c), ref["mean"].get(c)
        if not _isnum(v) or not sd or mu is None or c == "side_left":
            continue
        lo, hi = mu - OOD_SIGMA * sd, mu + OOD_SIGMA * sd
        if v < lo or v > hi:
            out.append(c)
            x.iat[0, x.columns.get_loc(c)] = min(max(v, lo), hi)
    return x, out


def _stat(df: pd.DataFrame, col: str, fn, nd: int = 2):
    s = df[col].dropna()
    return None if s.empty else round(float(fn(s)), nd)


def _foot_summary(log, side_code: str) -> dict:
    """Display values for one foot: calibrated zone forces, climate, motion and data quality."""
    df, q = log.df, log.quality
    steps = df["steps"].dropna().to_numpy()
    increments = np.diff(steps) if len(steps) > 1 else np.array([])
    return {
        "zones": pattern_model.zone_peaks(log, side_code),           # calibrated force per zone
        "raw": {z: {"mean": _stat(df, z, np.mean, 1), "peak": _stat(df, z, np.max, 1)} for z in ZONES},
        "pressureUnit": q.get("pressure_unit"),
        "skinTemp": _stat(df, "skin_temp", np.mean),
        "shoeTemp": _stat(df, "shoe_temp", np.mean),
        "irAmbient": _stat(df, "ir_ambient", np.mean),
        "temp": _stat(df, "temp", np.mean),
        "humidity": _stat(df, "rh", np.mean, 1),
        "acceleration": _stat(df, "accel", np.mean),
        # Sum of increments: survives the shoe's step counter resetting during the recording.
        "steps": int(increments[increments > 0].sum()) if len(steps) > 1 else None,
        "readings": q.get("rows"),
        "durationS": q.get("duration_s"),
        "sensors": q.get("sensors"),
        "allZero": all(df[z].fillna(0).eq(0).all() for z in ZONES),
        "quality": q,
    }


def _risk_estimate(meta: dict, left, right, feats: dict) -> dict | None:
    """Per-foot DFU risk (low / moderate / high) from the trainable classifier.

    Always returned; `isStarter` marks the bundled model trained on simulated data so the
    dashboard can label it as experimental until a model is trained on real labelled sessions."""
    try:
        art = load_active()
    except NoModelError:
        return None
    reg = art["registry"]
    if art["feature_version"] != FEATURE_VERSION:
        return None
    model, classes = art["model"], art["classes"]
    out = {"model": {"version": reg["version"], "algorithm": reg["algorithm"], "dataSource": reg["data_source"],
                     "trainedOn": reg["n_samples"], "metrics": reg["metrics"],
                     "isStarter": reg["data_source"] == "synthetic-bootstrap"}}
    for side in ("left", "right"):
        x = pd.DataFrame([feats[side]]).reindex(columns=art["features"]).astype(float)
        x, outside = _clip_to_training(x, art["reference"])
        proba_c = _proba_full(model, x, classes)[0]
        proba = {c: 0.0 for c in LABELS} | {c: float(p) for c, p in zip(classes, proba_c)}
        score = float(_risk(proba_c[None, :], classes)[0])
        out[side] = {"riskLevel": max(proba, key=proba.get).upper(), "score": int(round(score)),
                     "probabilities": {k: round(v, 4) for k, v in proba.items()},
                     "drivers": _drivers(model, x, classes, art["reference"], score),
                     # Features outside the training range (clipped to its edge): the more there are,
                     # the less this estimate can be relied on.
                     "outOfRange": {"count": len(outside), "of": int(x.shape[1]),
                                    "features": [feature_label(c) for c in outside[:6]]}}
    return out


def parse_pair(left_csv: str, right_csv: str):
    """Parse both logs; errors name the file ("Left shoe log: ...") so the user knows which to fix."""
    logs = []
    for side, text in (("Left", left_csv), ("Right", right_csv)):
        try:
            logs.append(parse_sensor_csv(text or ""))
        except SensorParseError as e:
            raise SensorParseError(f"{side} shoe log: {e}") from e
    return logs


MODEL_IDS = ("kmeans", "isolation_forest", "risk_classifier", "ai_analysis")
DEFAULT_MODEL_IDS = ("kmeans", "isolation_forest", "risk_classifier")  # AI analysis is opt-in: it costs credit


class ModelSelectionError(ValueError):
    pass


def available_models() -> list[dict]:
    """The three models a prediction can run, with their real names (for the model checklist)."""
    try:
        cfg = pattern_model.load()["config"]
        pattern_ok, pattern_note = True, cfg.get("name", "Southampton-trained model")
    except Exception as e:  # noqa: BLE001
        pattern_ok, pattern_note = False, str(e)
    risk = {"id": "risk_classifier", "available": False, "name": "Ulcer risk classifier",
            "description": "Low / moderate / high diabetic-foot-ulcer risk per foot.", "note": "No active model."}
    try:
        reg = load_active()["registry"]
        algo = reg["algorithm"].replace("_", " ").title()
        starter = reg["data_source"] == "synthetic-bootstrap"
        risk.update(available=True, name=f"{algo} - ulcer risk classifier",
                    note=("starter model trained on simulated data" if starter
                          else f"trained on {reg['n_samples']} labelled feet ({reg['version']})"),
                    isStarter=starter)
    except NoModelError:
        pass
    return [
        {"id": "kmeans", "available": pattern_ok, "name": "KMeans clustering (2 groups)",
         "description": "Which of the 2 sensor-pattern groups the session resembles.",
         "note": f"{pattern_note} - trained in Google Colab"},
        {"id": "isolation_forest", "available": pattern_ok, "name": "Isolation Forest anomaly detector",
         "description": "Whether the session's sensor pattern is typical or unusual (0-100 anomaly index).",
         "note": f"{pattern_note} - trained in Google Colab"},
        risk,
        {"id": "ai_analysis", "available": ai_analysis.available(),
         "name": "AI analysis (OpenRouter LLMs)",
         "description": "A large language model reads the session summary with a clinical prompt and gives its own assessment.",
         "note": (f"{len(ai_analysis.load_settings()['models'])} models best-first with automatic fallback, "
                  f"{len(ai_analysis.api_keys())} API key(s)") if ai_analysis.available() else "set OPENROUTER_API_KEYS to enable"},
    ]


def predict(meta: dict, left_csv: str, right_csv: str, models: list[str] | None = None,
            activity: str | None = None) -> dict:
    chosen = set(DEFAULT_MODEL_IDS if models is None else models)  # None = all models except the AI
    selected = [m for m in MODEL_IDS if m in chosen]
    unknown = sorted(chosen - set(MODEL_IDS))
    if unknown:
        raise ModelSelectionError(f"Unknown model(s): {', '.join(unknown)}. Choose from: {', '.join(MODEL_IDS)}.")
    if not selected:
        raise ModelSelectionError("Select at least one model to run.")
    if activity is not None and activity not in activity_mod.ACTIVITIES:
        raise ModelSelectionError(f"Unknown activity '{activity}'. Choose from: {', '.join(activity_mod.ACTIVITIES)}.")
    left, right = parse_pair(left_csv, right_csv)
    detected = activity_mod.detect(left, right)
    used_activity = activity or detected["activity"]  # no selection -> use what the data shows
    try:
        pattern = pattern_model.analyse(left, right, used_activity)
    except pattern_model.PatternModelError as e:
        raise NoModelError(str(e)) from e
    calibration = pattern["model"]
    activity_model = pattern["activityModel"]
    use_km, use_if = "kmeans" in selected, "isolation_forest" in selected
    if not use_km:
        pattern.update(cluster=None, clusterSummary=None, clusterDistances=None)
    if not use_if:
        pattern.update(sensorPattern=None, isAnomaly=None, anomalyIndex=None, anomalyThreshold=None)
    if not (use_km or use_if):
        pattern = None
    feats = session_features(meta, left, right)
    abs_dt = feats["abs_delta_t"]

    feet = {"left": _foot_summary(left, "L"), "right": _foot_summary(right, "R")}
    flags, warnings = [], []
    for side, log in (("left", left), ("right", right)):
        warnings += [f"{side.capitalize()} log: {w}" for w in log.quality.get("warnings", [])]
        if feet[side]["allZero"]:
            flags.append({"code": "NO_LOAD", "side": side, "severity": "high",
                          "message": f"{side.capitalize()} shoe: every FSR reading is 0, so no foot load was recorded. "
                                     "The result below is not meaningful - record again while wearing and walking."})
        f = feats[side]
        if log.quality.get("pressure_unit") == "kPa":  # legacy firmware reports calibrated kPa
            zone = max(("toe", "met"), key=lambda z: f[f"p_{z}_p95"])
            if f[f"p_{zone}_p95"] > HIGH_PRESSURE_KPA:
                flags.append({"code": "HIGH_PEAK_PRESSURE", "side": side, "severity": "moderate",
                              "message": f"{side.capitalize()} foot: forefoot peak pressure {f[f'p_{zone}_p95']:.0f} kPa "
                                         f"at the {ZONE_NAMES[zone]} exceeds the 200 kPa in-shoe offloading target."})
        rh_frac = f.get("rh_frac_over_75")
        if rh_frac is not None and math.isfinite(rh_frac) and rh_frac > 0.5:
            flags.append({"code": "HIGH_HUMIDITY", "side": side, "severity": "low",
                          "message": f"{side.capitalize()} shoe: in-shoe humidity above 75% for "
                                     f"{rh_frac * 100:.0f}% of the recording (skin maceration risk)."})

    if activity and activity != detected["activity"] and detected["confidence"] != "low":
        warnings.insert(0, f"You selected {activity}, but the recording looks like {detected['activity']} "
                           f"({detected['reason']}). Check the selection: it decides which activity model is used.")
    ls, rs = left.quality.get("sensors", {}), right.quality.get("sensors", {})
    if (ls.get("temperature") or ls.get("motion")) and not (rs.get("temperature") or rs.get("motion")):
        warnings.insert(0, "The left file has temperature/motion readings but the right file has none. On this hardware "
                           "the right shoe carries those sensors, so check the two files were not swapped.")

    has_dt = abs_dt is not None and math.isfinite(abs_dt)
    if has_dt and abs_dt > 2.2:
        warmer = "left" if feats["left"]["t_mean"] > feats["right"]["t_mean"] else "right"
        flags.insert(0, {"code": "DELTA_T", "side": warmer, "severity": "high",
                         "message": f"Left/right temperature difference of {abs_dt:.1f} °C (> 2.2 °C) with the {warmer} "
                                    "foot warmer - an established early sign of inflammation. If it persists on two "
                                    "consecutive days, reduce activity and consult a clinician."})

    risk = _risk_estimate(meta, left, right, feats) if "risk_classifier" in selected else None
    ai = None
    if "ai_analysis" in selected:
        act_info = {"selected": activity, "detected": detected}
        try:
            ai = ai_analysis.analyse(meta, left, right, act_info)
        except ai_analysis.AIAnalysisError as e:
            ai = {"error": str(e), "attempts": e.attempts}

    # Headline: the anomaly detector if selected, else the risk classifier, else the KMeans group.
    if use_if:
        if pattern["isAnomaly"]:
            level, status = "anomaly", "Unusual sensor pattern"
        elif pattern["anomalyIndex"] >= pattern["anomalyThreshold"] - 5:
            level, status = "borderline", "Borderline sensor pattern"
        else:
            level, status = "normal", "Typical sensor pattern"
    elif risk:
        worst = max((risk["left"]["riskLevel"].lower(), risk["right"]["riskLevel"].lower()), key=LABELS.index)
        level = {"low": "normal", "moderate": "borderline", "high": "anomaly"}[worst]
        status = f"{worst.capitalize()} ulcer risk"
    elif ai and ai.get("result"):
        worst = ai["result"]["overall_risk"]
        level = {"low": "normal", "moderate": "borderline", "high": "anomaly"}[worst]
        status = f"{worst.capitalize()} risk (AI analysis)"
    elif use_km:
        level, status = "normal", f"Sensor-pattern group {pattern['cluster']}"
    elif ai:
        raise NoModelError(f"AI analysis failed: {ai['error']}")
    else:
        raise NoModelError("The risk classifier is not available - train one from the admin page.")
    return {
        "overallLevel": level,
        "overallStatus": status,
        "modelsUsed": [m for m in selected if (m != "risk_classifier" or risk) and (m != "ai_analysis" or ai)],
        "activity": {"selected": activity, "detected": detected, "used": used_activity, "model": activity_model},
        "abs_deltaT": f"{abs_dt:.2f}" if has_dt else None,
        "pattern": pattern,
        "left": feet["left"],
        "right": feet["right"],
        "risk": risk,
        "ai": ai,
        "clinicalFlags": flags,
        "warnings": warnings,
        "model": calibration,
    }
