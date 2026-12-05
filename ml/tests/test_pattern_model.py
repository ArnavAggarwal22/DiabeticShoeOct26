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

from app import pattern_model  # noqa: E402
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
        v = (0, 0, 0, 0) if zero else (100 + 7 * k, 600 + 40 * k, 900 - 20 * k, 50 + k)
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
