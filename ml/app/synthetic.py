"""Synthetic bootstrap data.

Until real, clinically-labelled recordings are uploaded on /admin, the service needs *some*
model. We simulate plausible bilateral insole recordings (walking or standing, with
weight-scaled plantar loads, inflammatory hot-spots, sweat build-up) for a population of
virtual patients and label each foot with the legacy rule engine + IWGDF clinical risk points.

The resulting "bootstrap" model therefore reproduces expert rules, not real outcomes. It is
clearly flagged as such in the API and UI and is replaced as soon as a model is trained on
real data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .features import session_features
from .parsing import ParsedLog
from .rules import clinical_risk_points, rule_scores

# Typical healthy in-shoe load per zone, kPa per kg body weight (quiet standing level).
# Walking peaks are ~1.45x this, giving ~130-200 kPa forefoot peaks for a 70 kg adult.
HEALTHY_LOAD = {"toe": 1.3, "met": 1.9, "heel": 2.0, "mid": 0.6}
WALK_PEAK = 1.45


def _gait_shape(phase: np.ndarray, zone: str) -> np.ndarray:
    """Normalised loading profile over a gait cycle (stance = first 60%)."""
    stance = phase < 0.6
    s = np.clip(phase / 0.6, 0, 1)
    centre = {"heel": 0.15, "mid": 0.45, "met": 0.75, "toe": 0.9}[zone]
    width = {"heel": 0.16, "mid": 0.22, "met": 0.16, "toe": 0.12}[zone]
    return np.where(stance, np.exp(-0.5 * ((s - centre) / width) ** 2), 0.0)


def _simulate_foot(rng: np.random.Generator, n: int, fs: float, weight: float, walking: bool,
                   severity: float, hot_zone: str, base_temp: float, base_rh: float, meta: dict) -> pd.DataFrame:
    t = np.arange(n) / fs
    data = {"t": t}
    cadence = rng.uniform(0.85, 1.25)  # seconds per stride
    phase = ((t + rng.uniform(0, cadence)) % cadence) / cadence
    for zone, k in HEALTHY_LOAD.items():
        mean = k * weight * rng.uniform(0.75, 1.25)
        if meta.get("neuropathy") and zone in ("met", "toe"):
            mean *= rng.uniform(1.0, 1.35)
        if meta.get("deformity") and zone in ("met", "toe"):
            mean *= rng.uniform(1.05, 1.4)
        if zone == hot_zone:
            mean *= 1 + severity * rng.uniform(0.8, 2.4)
        if walking:
            sig = mean * WALK_PEAK * _gait_shape(phase, zone)
        else:
            sig = mean * (1 + 0.04 * np.sin(2 * np.pi * t / rng.uniform(4, 9)))
        sig = sig + rng.normal(0, 0.04 * mean + 2, n)
        data[zone] = np.clip(sig, 0, None)

    inflam = severity * rng.uniform(0.5, 3.8)
    drift = rng.normal(0, 0.15) * t / 60
    data["temp"] = base_temp + inflam + drift + rng.normal(0, 0.12, n)
    sweat = severity * rng.uniform(0, 35)
    data["rh"] = np.clip(base_rh + sweat + rng.normal(0, 1.5, n) + 2 * t / max(t[-1], 1), 0, 100)
    return pd.DataFrame(data)


def _patient(rng: np.random.Generator) -> tuple[dict, float]:
    r = float(rng.beta(1.3, 2.4))  # latent risk
    sex = "Male" if rng.random() < 0.55 else "Female"
    height = rng.normal(172 if sex == "Male" else 160, 7)
    meta = {
        "age": int(np.clip(rng.normal(58 + 10 * r, 11), 25, 90)),
        "sex": sex,
        "weight_kg": round(float(np.clip(rng.normal(74 + 12 * r, 13), 40, 150)), 1),
        "height_cm": round(float(height), 1) if rng.random() < 0.7 else None,
        "diabetes_years": round(float(np.clip(rng.normal(6 + 14 * r, 5), 0, 50)), 1) if rng.random() < 0.8 else None,
        "hba1c": round(float(np.clip(rng.normal(7 + 2.5 * r, 1.1), 5, 14)), 1) if rng.random() < 0.7 else None,
        "neuropathy": bool(rng.random() < 0.1 + 0.7 * r),
        "pad": bool(rng.random() < 0.05 + 0.35 * r),
        "deformity": bool(rng.random() < 0.1 + 0.45 * r),
        "prior_ulcer": bool(rng.random() < 0.02 + 0.45 * r ** 2),
        "prior_amputation": bool(rng.random() < 0.01 + 0.12 * r ** 3),
    }
    return meta, r


def _label(score: float) -> str:
    if score >= 30:
        return "high"
    if score >= 17:
        return "moderate"
    return "low"


def generate_sessions(n_patients: int, seed: int = 42) -> list[dict]:
    """Return session dicts: {patient_id, meta, left_df, right_df, left_label, right_label}."""
    rng = np.random.default_rng(seed)
    sessions = []
    for i in range(n_patients):
        meta, r = _patient(rng)
        walking = rng.random() < 0.65
        fs = 10.0
        n = int(rng.integers(250, 700))
        base_temp = rng.normal(30.2, 1.0)
        base_rh = rng.normal(44, 7)
        affected = "left" if rng.random() < 0.5 else "right"
        sev = {affected: float(np.clip(r * rng.uniform(0.5, 1.4), 0, 1.3)),
               ("right" if affected == "left" else "left"): float(r * rng.uniform(0, 0.35))}
        hot = rng.choice(["met", "toe", "heel", "met"])
        dfs = {side: _simulate_foot(rng, n, fs, meta["weight_kg"], walking, sev[side], hot,
                                    base_temp + rng.normal(0, 0.25), base_rh, meta) for side in ("left", "right")}
        abs_dt = abs(dfs["left"]["temp"].mean() - dfs["right"]["temp"].mean())
        pts = clinical_risk_points(meta)
        labels = {}
        for side in ("left", "right"):
            dfu = rule_scores(dfs[side], meta["weight_kg"], abs_dt)["DFU"]
            warmer = dfs[side]["temp"].mean() >= dfs["right" if side == "left" else "left"]["temp"].mean()
            score = dfu + pts + (8 if (abs_dt > 2.2 and warmer) else 0) + rng.normal(0, 4)
            labels[side] = _label(score)
        sessions.append({"patient_id": f"SYN-{i:04d}", "meta": meta, "left_df": dfs["left"], "right_df": dfs["right"],
                         "left_label": labels["left"], "right_label": labels["right"]})
    return sessions


def synthetic_training_rows(n_patients: int, seed: int = 42) -> tuple[list[dict], list[str], list[str]]:
    """Feature rows, labels and group ids (patient) for the bootstrap dataset."""
    X, y, groups = [], [], []
    for s in generate_sessions(n_patients, seed):
        feats = session_features(s["meta"], ParsedLog(s["left_df"]), ParsedLog(s["right_df"]))
        for side in ("left", "right"):
            X.append(feats[side])
            y.append(s[f"{side}_label"])
            groups.append(s["patient_id"])
    return X, y, groups


def to_sensor_csv(df: pd.DataFrame, start_s: float = 20 * 3600 + 45 * 60) -> str:
    """Render a simulated foot back into the firmware CSV format (used for demo files)."""
    k = config.PRESSURE_SCALE
    lines = ["Time,P1_Toe,P2_Met,P3_Heel,P4_Mid,Temp,Hum"]
    for row in df.itertuples(index=False):
        s = start_s + row.t
        hh, mm, ss = int(s // 3600) % 24, int(s % 3600 // 60), s % 60
        lines.append(f"{hh:02d}:{mm:02d}:{ss:06.3f},{row.toe / k:.2f},{row.met / k:.2f},"
                     f"{row.heel / k:.2f},{row.mid / k:.2f},{row.temp:.1f},{row.rh:.1f}")
    return "\n".join(lines)


DEMO_SCENARIOS = {
    "healthy": {"severity": 0.0, "other": 0.0, "delta_t": 0.2, "meta": {"age": 46, "sex": "Male", "weight_kg": 64, "height_cm": 171,
                                                       "diabetes_years": 3, "hba1c": 6.8, "neuropathy": False,
                                                       "pad": False, "deformity": False, "prior_ulcer": False,
                                                       "prior_amputation": False}},
    "moderate": {"severity": 0.55, "other": 0.1, "delta_t": 1.4, "meta": {"age": 61, "sex": "Female", "weight_kg": 78,
                                                          "height_cm": 160, "diabetes_years": 12, "hba1c": 8.4,
                                                          "neuropathy": True, "pad": False, "deformity": True,
                                                          "prior_ulcer": False, "prior_amputation": False}},
    "critical": {"severity": 1.15, "other": 0.05, "delta_t": 3.1, "meta": {"age": 67, "sex": "Male", "weight_kg": 88,
                                                           "height_cm": 174, "diabetes_years": 19, "hba1c": 9.6,
                                                           "neuropathy": True, "pad": True, "deformity": True,
                                                           "prior_ulcer": True, "prior_amputation": False}},
}


# How far each demo pushes the force excursions above the training sessions' typical values
# ((side, sensor site) -> multiplier), plus the right shoe's climate readings.
DEMO_PATTERNS = {
    "healthy": {"boost": {}, "skin": 31.2, "shoe": 27.4, "rh": 52.0},
    "moderate": {"boost": {("L", "1stMet"): 1.45, ("L", "GT"): 1.3}, "skin": 32.4, "shoe": 28.6, "rh": 66.0},
    "critical": {"boost": {("L", "1stMet"): 2.6, ("L", "GT"): 2.4, ("R", "Calc"): 1.9, ("R", "5thMet"): 3.0},
                 "skin": 34.6, "shoe": 30.1, "rh": 83.0},
}


def _training_like(rng: np.random.Generator, stats: dict, n: int, boost: float) -> np.ndarray:
    """Series whose mean / std / min / max resemble one sensor's training statistics."""
    lo, hi = stats["Max"] - stats["Range"], stats["Max"]
    span = max(hi - lo, 1e-6)
    p = float(np.clip((stats["Mean"] - lo) / span, 0.03, 0.97))
    var = min((stats["Std"] / span) ** 2, p * (1 - p) * 0.95)
    k = p * (1 - p) / var - 1
    u = rng.beta(p * k, (1 - p) * k, n)
    u[np.argmin(u)], u[np.argmax(u)] = 0.0, 1.0
    return lo + span * boost * u


def _terminal_log(fsr: dict[int, np.ndarray], extras: dict | None, start_s: float, dt: float = 3.0) -> str:
    """Render readings in the firmware's serial-terminal format (as saved from the phone app)."""
    def clock(s: float) -> str:
        s %= 86400
        return f"{int(s // 3600):02d}:{int(s % 3600 // 60):02d}:{s % 60:06.3f}"

    n = len(next(iter(fsr.values())))
    lines = []
    for i in range(n):
        t = start_s + i * dt
        lines += [clock(t), f"{clock(t)} ===== SMART SHOE ====="]
        if extras:
            lines += [f"{clock(t + .04)} Shoe Temp: {extras['shoe'][i]:.2f} C",
                      f"{clock(t + .04)} Humidity: {extras['rh'][i]:.2f} %",
                      f"{clock(t + .36)} Skin/Object: {extras['skin'][i]:.2f} C",
                      f"{clock(t + .36)} IR Ambient: {extras['ambient'][i]:.2f} C"]
        lines.append(f"{clock(t + .36)} --- FSR RAW ADC ---")
        lines += [f"{clock(t + .37)} FSR {k}: {int(fsr[k][i])}" for k in sorted(fsr)]
        if extras:
            ax, ay, az, gx, gy, gz = extras["imu"][i]
            lines += [f"{clock(t + .5)} --- MOTION ---",
                      f"{clock(t + .5)} AX: {ax:.2f} AY: {ay:.2f} AZ: {az:.2f}",
                      f"{clock(t + .5)} GX: {gx:.2f} GY: {gy:.2f} GZ: {gz:.2f}",
                      f"{clock(t + .5)} Acceleration: {extras['accel'][i]:.2f} g",
                      f"{clock(t + .5)} Steps Estimate: {int(extras['steps'][i])}"]
        lines.append(f"{clock(t + .5)} --------------------")
    return "\n".join(lines) + "\n"


def demo_session(scenario: str, seed: int = 7, n: int = 40) -> dict:
    """Deterministic demo recording in the current firmware's terminal-log format.

    Left shoe: FSR readings only. Right shoe: FSR + temperature, humidity, IR and motion — the same
    sensor split as the real hardware. Force statistics are drawn around the Southampton-trained
    model's training sessions ("healthy") or pushed away from them ("moderate", "critical").
    """
    from . import pattern_model  # local import: pattern_model is optional for training-only use

    spec, pattern = DEMO_SCENARIOS[scenario], DEMO_PATTERNS[scenario]
    model = pattern_model.load()
    cal = model["config"]["force_calibration"]["adc"]
    site_for_zone = {zone: site for site, zone in model["config"]["force_sensors"].items()}
    rng = np.random.default_rng(seed)
    out = {"meta": dict(spec["meta"])}
    for side, name in (("L", "left"), ("R", "right")):
        fsr = {}
        for k, zone in enumerate(config.FSR_ZONES, start=1):
            site = site_for_zone.get(zone)
            if site is None:
                continue
            stats = {s: model["train_mean"][f"{side}_Force_{site}_{s}"] for s in ("Mean", "Std", "Max", "Range")}
            newtons = _training_like(rng, stats, n, pattern["boost"].get((side, site), 1.0))
            fsr[k] = np.clip(np.round((newtons - cal.get("offset", 0.0)) / cal["scale"]), 0, config.ADC_FULL_SCALE)
        extras = None
        if side == "R":
            walk = np.sin(np.linspace(0, 6 * np.pi, n))
            extras = {
                "skin": pattern["skin"] + 0.15 * walk + rng.normal(0, 0.05, n),
                "shoe": pattern["shoe"] + np.linspace(0, 0.6, n) + rng.normal(0, 0.03, n),
                "rh": np.clip(pattern["rh"] + np.linspace(0, 3, n) + rng.normal(0, 0.4, n), 0, 100),
                "ambient": pattern["shoe"] - 0.4 + rng.normal(0, 0.05, n),
                "imu": np.column_stack([rng.normal(-0.15, 0.2, n), rng.normal(-0.58, 0.2, n), rng.normal(-0.89, 0.15, n),
                                        rng.normal(1.5, 25, n), rng.normal(-2.4, 25, n), rng.normal(-1.5, 15, n)]),
                "accel": np.abs(rng.normal(1.07, 0.18, n)),
                "steps": np.cumsum(rng.integers(2, 4, n)),
            }
        out[f"{name}_csv"] = _terminal_log(fsr, extras, start_s=22 * 3600 + 48 * 60 + 45.458)
    return out
