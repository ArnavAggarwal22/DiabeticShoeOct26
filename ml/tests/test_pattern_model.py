"""Tests for the terminal-log parser and the Southampton-trained sensor-pattern model.

Run from the ml/ folder:  .venv/Scripts/python -m pytest -q
"""
from __future__ import annotations

import gzip
import json
import os
import pickle

import numpy as np
import pandas as pd
import pytest

from app import config, pattern_model  # noqa: E402
from app.parsing import SensorParseError, parse_sensor_csv  # noqa: E402
from app.safe_pickle import UnsafeModelError, safe_load  # noqa: E402
from app.synthetic import demo_session  # noqa: E402

LEFT_BLOCK = """{t}
{t} ===== SMART SHOE =====
{t} --- FSR RAW ADC ---
{t} FSR 1: {a}
{t} FSR 2: {b}
{t} FSR 3: {c}
{t} FSR 4: {d}
{t} --------------------
"""
RIGHT_BLOCK = """{t}
{t} ===== SMART SHOE =====
{t} Shoe Temp: 22.30 C
{t} Humidity: 63.66 %
{t} Skin/Object: 21.51 C
{t} IR Ambient: 21.47 C
{t} --- FSR RAW ADC ---
{t} FSR 1: {a}
{t} FSR 2: {b}
{t} FSR 3: {c}
{t} FSR 4: {d}
{t} --- MOTION ---
{t} AX: -0.15 AY: -0.58 AZ: -0.89
{t} GX: 1.53 GY: -2.51 GZ: -1.57
{t} Acceleration: 1.07 g
{t} Steps Estimate: {s}
{t} --------------------
"""


def make_log(block: str, n: int = 12, zero: bool = False) -> str:
    out = []
    for k in range(n):
        sec = 22 * 3600 + 48 * 60 + 45 + 3 * k
        t = f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}.458"
        # FSR 1-4 = toe, mid (5th met), met (1st met), heel (config.FSR_ZONES default)
        v = (0, 0, 0, 0) if zero else (100 + 7 * k, 50 + k, 600 + 40 * k, 900 - 20 * k)
        out.append(block.format(t=t, a=v[0], b=v[1], c=v[2], d=v[3], s=4 + 2 * k))
    return "".join(out)


# --- parser --------------------------------------------------------------------------------

def test_left_terminal_log_fsr_only():
    log = parse_sensor_csv(make_log(LEFT_BLOCK))
    q, df = log.quality, log.df
    assert q["format"] == "terminal log" and q["pressure_unit"] == "adc"
    assert q["rows"] == 12 and q["has_time_column"] and abs(q["duration_s"] - 33) < 1e-6
    assert q["sensors"]["pressure"] == ["toe", "met", "heel", "mid"] and not q["sensors"]["temperature"]
    assert df["met"].iloc[-1] == 600 + 40 * 11 and df["temp"].isna().all()


def test_right_terminal_log_all_sensors():
    df = parse_sensor_csv(make_log(RIGHT_BLOCK)).df
    last = df.iloc[-1]
    assert (last.skin_temp, last.shoe_temp, last.ir_ambient, last.rh) == (21.51, 22.30, 21.47, 63.66)
    assert last.temp == 21.51  # skin (IR object) temperature is preferred
    assert (last.ax, last.ay, last.az, last.gz, last.accel) == (-0.15, -0.58, -0.89, -1.57, 1.07)
    assert df["steps"].tolist() == [4 + 2 * k for k in range(12)]


@pytest.mark.parametrize("variant", ["quoted_csv", "crlf_bom_header", "no_timestamps", "no_headers_or_separators"])
def test_terminal_log_variants(variant):
    text = make_log(RIGHT_BLOCK)
    lines = text.splitlines()
    if variant == "quoted_csv":
        text = "\n".join(f'"{ln[:12]}","{ln[13:]}"' if len(ln) > 13 else f'"{ln}"' for ln in lines)
    elif variant == "crlf_bom_header":
        text = "﻿Time,Message\r\n" + "\r\n".join(f"{ln[:12]},{ln[13:]}" for ln in lines)
    elif variant == "no_timestamps":
        text = "\n".join(ln[13:] for ln in lines)
    elif variant == "no_headers_or_separators":
        text = "\n".join(ln for ln in lines if "=====" not in ln and "---" not in ln)
    df = parse_sensor_csv(text).df
    assert len(df) == 12 and df["heel"].iloc[0] == 900 and df["rh"].iloc[0] == 63.66


def test_all_zero_fsr_is_flagged():
    q = parse_sensor_csv(make_log(LEFT_BLOCK, n=5, zero=True)).quality
    assert any("All FSR sensors read 0" in w for w in q["warnings"])


def test_legacy_table_still_supported():
    text = "Time,P1_Toe,P2_Met,P3_Heel,P4_Mid,Temp,Hum\n" + "\n".join(
        f"20:45:{18 + i // 10:02d}.{(i % 10) * 100:03d}, 0.95, 1.31, 1.42, 0.41, 30.4, 42.1" for i in range(30))
    log = parse_sensor_csv(text)
    assert log.quality["pressure_unit"] == "kPa" and np.isclose(log.df["toe"].iloc[0], 95.0)


def test_unrecognised_file_is_rejected_clearly():
    with pytest.raises(SensorParseError, match="FSR"):
        parse_sensor_csv("hello\nworld\nthis is not a log")


# --- Southampton pattern model -------------------------------------------------------------

def test_model_loads_and_features_cover_all_41_columns():
    m = pattern_model.load()
    assert len(m["feature_columns"]) == 41 and len(m["clusters"]) == 2
    left, right = parse_sensor_csv(make_log(LEFT_BLOCK)), parse_sensor_csv(make_log(RIGHT_BLOCK))
    values, missing = pattern_model.build_features(left, right)
    assert set(values) == set(m["feature_columns"])
    # Only temperature features are unavailable (left shoe has none; temperature off by default).
    assert missing and all("_Temp_" in c for c in missing)
    assert all(np.isfinite(v) for c, v in values.items() if c not in missing)


def test_sklearn_version_reproduces_training_math_exactly():
    """The model was trained with scikit-learn 1.6.1; the service may run a newer version. Recompute
    scaler, KMeans and Isolation Forest from the stored fitted arrays and compare."""
    m = pattern_model.load()
    sc, km, ifo, cols = m["scaler"], m["kmeans"], m["isolation_forest"], m["feature_columns"]

    def c_n(n):
        n = float(n)
        return 0.0 if n <= 1 else 1.0 if n == 2 else 2.0 * (np.log(n - 1.0) + np.euler_gamma) - 2.0 * (n - 1.0) / n

    rng = np.random.default_rng(1)
    X = sc.mean_ + sc.scale_ * rng.normal(0, 1.5, size=(200, len(cols)))
    Z = (X - sc.mean_) / sc.scale_
    depth = np.zeros(len(Z))
    for tree, feats in zip(ifo.estimators_, ifo.estimators_features_):
        t, sub = tree.tree_, Z[:, feats]
        for r in range(len(Z)):
            node, d = 0, 0
            while t.children_left[node] != -1:
                node = t.children_left[node] if sub[r, t.feature[node]] <= t.threshold[node] else t.children_right[node]
                d += 1
            depth[r] += d + c_n(t.n_node_samples[node])
    expected_score = 2.0 ** (-(depth / len(ifo.estimators_)) / c_n(ifo.max_samples_))
    expected_cluster = np.argmin(((Z[:, None, :] - km.cluster_centers_[None]) ** 2).sum(-1), axis=1)

    Zs = sc.transform(pd.DataFrame(X, columns=cols))
    assert np.allclose(Zs, Z)
    assert (km.predict(Zs) == expected_cluster).all()
    assert np.allclose(-ifo.score_samples(Zs), expected_score, atol=1e-12)


def test_demos_give_expected_patterns():
    results = {}
    for sc in ("healthy", "moderate", "critical"):
        d = demo_session(sc)
        results[sc] = pattern_model.analyse(parse_sensor_csv(d["left_csv"]), parse_sensor_csv(d["right_csv"]))
    assert results["healthy"]["sensorPattern"] == "Normal"
    assert results["critical"]["sensorPattern"] == "Anomaly"
    assert results["healthy"]["anomalyIndex"] < results["moderate"]["anomalyIndex"] < results["critical"]["anomalyIndex"]
    top = results["critical"]["topDeviations"][0]
    assert abs(top["z"]) > 3 and top["label"]


def test_safe_loader_blocks_code_execution(tmp_path):
    class Evil:
        def __reduce__(self):
            return (os.system, ("echo pwned",))
    bad = tmp_path / "evil.joblib"
    bad.write_bytes(pickle.dumps(Evil()))
    with pytest.raises(UnsafeModelError):
        safe_load(bad)


def test_gzip_upload_through_api():
    from fastapi.testclient import TestClient
    from app import main

    d = demo_session("healthy")
    raw = json.dumps({"meta": d["meta"], "left_csv": d["left_csv"], "right_csv": d["right_csv"]}).encode()
    body = gzip.compress(raw)
    assert len(body) < len(raw) / 3
    with TestClient(main.app) as c:
        r = c.post("/predict", content=body, headers={"Content-Type": "application/json", "Content-Encoding": "gzip"})
        assert r.status_code == 200, r.text
        assert r.json()["overallLevel"] == "normal"
        bad = c.post("/predict", content=b"not gzip", headers={"Content-Type": "application/json", "Content-Encoding": "gzip"})
        assert bad.status_code == 400


# --- regressions found by the dummy-data QA pass --------------------------------------------

SAMPLES = os.path.join(os.path.dirname(__file__), "..", "..", "samples")


def _sample(name: str) -> str:
    with open(os.path.join(SAMPLES, name), encoding="utf-8", newline="") as f:
        return f.read()


@pytest.mark.parametrize("name", ["left_walking_normal.txt", "right_walking_normal.txt", "left_forefoot_hotspot.txt",
                                  "right_hot_humid.txt", "right_walking_normal_export.csv"])
def test_sample_files_parse(name):
    log = parse_sensor_csv(_sample(name))
    assert log.quality["rows"] == 60 and log.quality["has_time_column"] and log.df["met"].max() > 0


def test_disconnected_temperature_probe_is_ignored():
    text = _sample("right_walking_normal.txt").replace("Skin/Object: 3", "Skin/Object: -127.00 C X").replace("C X", "", 0)
    text = __import__("re").sub(r"Skin/Object: -127\.00 C X[\d.]+ C", "Skin/Object: -127.00 C", text)
    log = parse_sensor_csv(text)
    assert log.df["skin_temp"].isna().all() and log.df["temp"].between(20, 40).all()  # falls back to shoe temp
    assert any("-127" in w for w in log.quality["warnings"])


def test_decimal_commas_are_read_as_decimals():
    text = __import__("re").sub(r"(Humidity|Skin/Object): (\d+)\.(\d+)", r"\1: \2,\3", _sample("right_walking_normal.txt"))
    ref = parse_sensor_csv(_sample("right_walking_normal.txt")).df
    df = parse_sensor_csv(text).df
    assert np.allclose(df["rh"], ref["rh"]) and np.allclose(df["skin_temp"], ref["skin_temp"])


def test_corrupted_adc_values_are_ignored():
    text = _sample("left_walking_normal.txt").replace("FSR 2: ", "FSR 2: 9", 1)  # e.g. "FSR 2: 921" -> "FSR 2: 9921"...
    text = __import__("re").sub(r"FSR 3: (\d+)", lambda m: "FSR 3: 25412541" if m.start() < 400 else m.group(0), text)
    log = parse_sensor_csv(text)
    assert log.df[["toe", "met", "heel", "mid"]].max().max() <= config.ADC_MAX
    assert any(f"outside 0-{config.ADC_MAX}" in w for w in log.quality["warnings"])


def test_board_values_above_4095_are_kept():
    # Real recordings reach ~16000 (steps of 16); these must not be thrown away as corrupted.
    text = _sample("left_walking_normal.txt").replace("FSR 4: 16352", "FSR 4: 26240", 1)  # FSR 4 = heel, near the ADS1115 maximum
    log = parse_sensor_csv(text)
    assert log.df["heel"].max() == 26240
    assert not any("outside 0-" in w for w in log.quality["warnings"])


def test_midnight_rollover_keeps_the_real_duration():
    lines = []
    for k in range(10):
        s = (23 * 3600 + 59 * 60 + 45 + 3 * k) % 86400
        t = f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}.000"
        lines += [f"{t} ===== SMART SHOE =====", *(f"{t} FSR {i}: {100 * i + k}" for i in range(1, 5)), f"{t} -----------"]
    q = parse_sensor_csv("\n".join(lines)).quality
    assert q["has_time_column"] and abs(q["duration_s"] - 27) < 1e-6


# --- activity (sitting / standing / walking) -------------------------------------------------

def _still_logs(level):
    """Left (FSR only) + right (with sensors) logs of a person standing or sitting still."""
    from app.synthetic import _terminal_log
    rng = np.random.default_rng(3)
    n = 40
    fsr = {k: np.clip(np.round(v * level + rng.normal(0, 20, n)), 0, 4095) for k, v in zip((1, 2, 3, 4), (500, 900, 1100, 300))}
    extras = {"skin": np.full(n, 31.0), "shoe": np.full(n, 27.0), "rh": np.full(n, 50.0), "ambient": np.full(n, 26.5),
              "imu": rng.normal(0, .02, (n, 6)), "accel": np.full(n, 1.0), "steps": np.full(n, 12)}
    return parse_sensor_csv(_terminal_log(fsr, None, 0)), parse_sensor_csv(_terminal_log(fsr, extras, 0))


def test_activity_is_detected_from_the_data():
    from app.activity import detect
    walk = detect(parse_sensor_csv(_sample("left_walking_normal.txt")), parse_sensor_csv(_sample("right_walking_normal.txt")))
    assert walk["activity"] == "walking" and walk["confidence"] == "high"  # step counter
    left_only = parse_sensor_csv(_sample("left_walking_normal.txt"))
    assert detect(left_only, left_only)["activity"] == "walking"           # no step counter: heel/forefoot shift
    assert detect(*_still_logs(1.0))["activity"] == "standing"
    assert detect(*_still_logs(0.05))["activity"] == "sitting"


def test_activity_specific_model_is_used_when_configured(monkeypatch):
    left, right = parse_sensor_csv(_sample("left_walking_normal.txt")), parse_sensor_csv(_sample("right_walking_normal.txt"))
    general = pattern_model.analyse(left, right, "walking")
    assert general["activityModel"]["specific"] is False and "no walking-specific" in general["activityModel"]["note"]
    cfg = pattern_model.load_config()
    cfg["activity_models"] = {"walking": cfg["model_file"]}  # pretend a walking model was added
    monkeypatch.setattr(pattern_model, "load_config", lambda: cfg)
    walking = pattern_model.analyse(left, right, "walking")
    assert walking["activityModel"] == {"file": cfg["model_file"], "specific": True, "note": "walking-specific model"}
    assert pattern_model.analyse(left, right, "sitting")["activityModel"]["specific"] is False  # others still general
