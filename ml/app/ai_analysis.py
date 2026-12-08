"""AI analysis: a large language model reads the session summary and gives its own assessment.

Flow for one analysis:
  1. Build a compact, de-identified JSON summary of the session (per-foot sensor statistics, a short
     excerpt of the raw readings, activity, profile, data-quality notes). No names or IDs are sent.
  2. Send it with a fixed clinical prompt (PROMPT below) to OpenRouter.
  3. Models are tried best-first (ml/models/ai_models.json). A model that errors, times out or returns
     an answer that is not valid JSON in the required shape is skipped and the next one is tried.
  4. API keys (OPENROUTER_API_KEYS, comma-separated) are used in order. When a key is invalid, out of
     credit or over its limit, the next key is used - for this request and for later ones (the
     service remembers which key is current; it re-checks key 1 after KEY_RETRY_AFTER_S).

The result says which model answered, with which key number, and lists every attempt.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

from . import config
from .parsing import ZONES, ParsedLog

log = logging.getLogger("smartsole")

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
MODELS_PATH = Path(os.getenv("AI_MODELS_CONFIG", config.BASE_DIR / "models" / "ai_models.json"))
KEY_RETRY_AFTER_S = int(os.getenv("AI_KEY_RETRY_AFTER_S", "3600"))
ZONE_NAMES = {"toe": "great toe", "met": "1st metatarsal head", "heel": "heel", "mid": "5th metatarsal head (outer forefoot)"}

PROMPT = """You are a clinical decision-support assistant for diabetic foot ulcer (DFU) prevention. You analyse \
recordings from SmartSole instrumented insoles and give a cautious, evidence-based assessment for a clinician.

## The device
- Each insole has 4 force-sensitive resistors (FSR): great toe, 5th metatarsal head (outer forefoot), \
1st metatarsal head (inner forefoot), and heel. Values are RAW ADC readings from a 16-bit ADS1115 (about 0-26400 with the 3.3 V supply; 0 = no load; values below ~26000 are not saturated): higher \
means more load. They are NOT \
calibrated to kPa or newtons, so compare zones, feet and time rather than judging absolute values.
- The right shoe also measures skin temperature (IR sensor), in-shoe temperature, humidity, motion and \
steps. The left shoe usually has FSR only, so a left/right temperature difference is often unavailable.
- One reading is taken roughly every 3 seconds, so individual steps are sampled, not fully captured.

## Evidence to apply (IWGDF 2023 guidance and plantar-pressure literature)
- A skin-temperature difference above 2.2 C between corresponding sites of the two feet (on two consecutive \
days) indicates inflammation and raised ulcer risk.
- Sustained high, focal pressure, especially under the metatarsal heads or great toe, is the main mechanical \
cause of plantar ulcers; marked left/right asymmetry or one zone carrying a disproportionate share of the \
load is a warning sign. The in-shoe peak-pressure target for at-risk feet is below 200 kPa.
- In-shoe humidity above about 75% for long periods softens skin (maceration) and raises risk.
- Clinical risk factors: loss of protective sensation (neuropathy), peripheral artery disease, foot \
deformity, previous ulcer or amputation (IWGDF risk categories 0-3), long diabetes duration and poor \
glycaemic control (high HbA1c).
- Activity matters: walking produces alternating heel/forefoot peaks; standing gives steady load; sitting \
gives little load.

## Rules
- Use only the data provided. Never invent measurements. If something is missing, say so.
- Lower your confidence when data quality is poor, the recording is short, sensors read zero, or the \
selected activity disagrees with what the data shows.
- This is screening support, not a diagnosis.
- Be concise: keep the whole JSON answer under about 450 words.

## Output
Reply with ONLY one JSON object, no markdown fences and no text before or after it, exactly in this shape:
{
  "overall_risk": "low" | "moderate" | "high",
  "risk_score": <integer 0-100>,
  "confidence": "low" | "medium" | "high",
  "iwgdf_risk_category": <integer 0-3, or null if it cannot be judged>,
  "summary": "<2-3 plain-language sentences for a clinician>",
  "key_findings": ["<finding citing the numbers it is based on>", "..."],
  "left_foot": {"risk": "low" | "moderate" | "high", "findings": ["..."]},
  "right_foot": {"risk": "low" | "moderate" | "high", "findings": ["..."]},
  "recommendations": ["<practical next step>", "..."],
  "data_quality_issues": ["..."]
}"""

_state_lock = threading.Lock()
_key_state = {"current": 0, "since": 0.0, "dead": {}}  # dead: key index -> (until, reason)
_model_skip: dict[str, tuple[float, str]] = {}          # model -> (until, reason): failed on every key recently


class AIAnalysisError(RuntimeError):
    def __init__(self, message: str, attempts: list[dict]):
        super().__init__(message)
        self.attempts = attempts


def api_keys() -> list[str]:
    raw = os.getenv("OPENROUTER_API_KEYS", "")
    keys = [k.strip() for k in raw.split(",") if k.strip()]
    for i in (1, 2, 3, 4, 5):  # also accept OPENROUTER_API_KEY_1 ... _5
        k = os.getenv(f"OPENROUTER_API_KEY_{i}", "").strip()
        if k and k not in keys:
            keys.append(k)
    return keys


def load_settings() -> dict:
    return json.loads(MODELS_PATH.read_text(encoding="utf-8"))


def available() -> bool:
    return bool(api_keys())


# --- data summary ----------------------------------------------------------------------------

def _num(v, nd=1):
    if v is None:
        return None
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return round(v, nd) if math.isfinite(v) else None


def _series_stats(s, nd=1) -> dict | None:
    s = s.dropna()
    if s.empty:
        return None
    return {"mean": _num(s.mean(), nd), "min": _num(s.min(), nd), "max": _num(s.max(), nd)}


def _foot_summary(log_: ParsedLog) -> dict:
    df, q = log_.df, log_.quality
    zones = {}
    for z in ZONES:
        s = df[z].dropna()
        if s.empty:
            zones[ZONE_NAMES[z]] = "not recorded"
            continue
        zones[ZONE_NAMES[z]] = {"mean": _num(s.mean(), 0), "p95": _num(np.percentile(s, 95), 0), "max": _num(s.max(), 0),
                                "share_of_total_load_pct": None}
    means = {z: df[z].dropna().mean() for z in ZONES if not df[z].dropna().empty}
    total = sum(means.values())
    for z, m in means.items():
        if total > 0 and isinstance(zones[ZONE_NAMES[z]], dict):
            zones[ZONE_NAMES[z]]["share_of_total_load_pct"] = _num(100 * m / total, 0)
    steps = df["steps"].dropna().to_numpy(float)
    inc = np.diff(steps) if len(steps) > 1 else np.array([])
    rh = df["rh"].dropna()
    # Short excerpt of the raw readings (up to 24, evenly spaced) so the model can see the pattern.
    idx = np.linspace(0, len(df) - 1, min(24, len(df))).astype(int)
    excerpt = {"seconds": [_num(df["t"].iloc[i], 0) for i in idx]}
    for z in ZONES:
        if df[z].notna().any():
            excerpt[ZONE_NAMES[z]] = [None if np.isnan(df[z].iloc[i]) else int(df[z].iloc[i]) for i in idx]
    return {
        "readings": q.get("rows"), "duration_s": q.get("duration_s"), "sensors": q.get("sensors"),
        "fsr_raw_adc_by_zone": zones,
        "skin_temperature_c": _series_stats(df["skin_temp"]),
        "in_shoe_temperature_c": _series_stats(df["shoe_temp"]),
        "humidity_pct": None if rh.empty else {**_series_stats(rh), "pct_time_above_75": _num(100 * (rh > 75).mean(), 0)},
        "steps_counted": int(inc[inc > 0].sum()) if len(steps) > 1 else None,
        "mean_acceleration_g": _num(df["accel"].dropna().mean(), 2) if df["accel"].notna().any() else None,
        "fsr_excerpt": excerpt,
        "data_quality_warnings": q.get("warnings", []),
    }


def build_payload(meta: dict, left: ParsedLog, right: ParsedLog, activity: dict) -> dict:
    profile = {k: v for k, v in meta.items() if v not in (None, "") and k != "activity"}
    lf, rf = _foot_summary(left), _foot_summary(right)
    lt, rt = (lf["skin_temperature_c"] or {}).get("mean"), (rf["skin_temperature_c"] or {}).get("mean")
    asym = {}
    for z in ZONES:
        a, b = left.df[z].dropna(), right.df[z].dropna()
        if not a.empty and not b.empty and (a.mean() + b.mean()) > 0:
            asym[ZONE_NAMES[z]] = _num(100 * (a.mean() - b.mean()) / (a.mean() + b.mean()), 0)
    return {
        "patient_profile": profile,
        "activity": {"selected_by_user": activity.get("selected"), "detected_from_data": activity.get("detected", {}).get("activity"),
                     "detection_reason": activity.get("detected", {}).get("reason")},
        "left_foot": lf,
        "right_foot": rf,
        "bilateral": {
            "skin_temperature_difference_c": _num(abs(lt - rt), 2) if lt is not None and rt is not None else None,
            "fsr_asymmetry_pct_left_minus_right": asym,
        },
        "units": {"fsr": "raw ADC (ADS1115, about 0-26400 at 3.3 V), not calibrated", "temperature": "deg C", "humidity": "% RH"},
    }


# --- OpenRouter calls ------------------------------------------------------------------------

_JSON_BLOCK = re.compile(r"\{.*\}", re.S)
_RISK = {"low", "moderate", "high"}


def _parse_answer(text: str) -> dict:
    """Extract and validate the JSON answer; raise ValueError if unusable."""
    if not text or not text.strip():
        raise ValueError("empty answer")
    cleaned = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    m = _JSON_BLOCK.search(cleaned)
    if not m:
        raise ValueError("no JSON object in the answer")
    data = json.loads(m.group(0))
    risk = str(data.get("overall_risk", "")).lower()
    if risk not in _RISK:
        raise ValueError(f"overall_risk must be low/moderate/high, got {data.get('overall_risk')!r}")
    score = data.get("risk_score")
    if not isinstance(score, (int, float)) or not 0 <= score <= 100:
        raise ValueError(f"risk_score must be 0-100, got {score!r}")
    if not isinstance(data.get("summary"), str) or not data["summary"].strip():
        raise ValueError("summary missing")
    out = {
        "overall_risk": risk,
        "risk_score": int(round(score)),
        "confidence": str(data.get("confidence", "medium")).lower() if str(data.get("confidence", "")).lower() in {"low", "medium", "high"} else "medium",
        "iwgdf_risk_category": data.get("iwgdf_risk_category") if data.get("iwgdf_risk_category") in (0, 1, 2, 3) else None,
        "summary": data["summary"].strip(),
    }
    for k in ("key_findings", "recommendations", "data_quality_issues"):
        v = data.get(k)
        out[k] = [str(x) for x in v][:10] if isinstance(v, list) else []
    for side in ("left_foot", "right_foot"):
        f = data.get(side) if isinstance(data.get(side), dict) else {}
        r = str(f.get("risk", "")).lower()
        out[side] = {"risk": r if r in _RISK else None,
                     "findings": [str(x) for x in f.get("findings", [])][:6] if isinstance(f.get("findings"), list) else []}
    return out


def _classify(status: int, body: str) -> str:
    """'key' -> try the next API key; 'model' -> try the next model."""
    low = body.lower()
    if status in (401, 402, 403):
        return "key"
    if status == 429 and any(w in low for w in ("key", "credit", "quota", "limit exceeded", "insufficient")):
        return "key"
    return "model"


MIN_AFFORDABLE_TOKENS = 1500  # below this the JSON answer is likely to be cut off


def _affordable_tokens(status: int, body: str) -> int | None:
    """OpenRouter's HTTP 402 'can only afford N' -> a max_tokens worth retrying with, else None."""
    if status != 402:
        return None
    m = re.search(r"can only afford (\d+)", body)
    if not m:
        return None
    n = int(m.group(1)) - 50  # small margin: the estimate is approximate
    return n if n >= MIN_AFFORDABLE_TOKENS else None


def _call(model: str, key: str, payload: dict, settings: dict, timeout: float, max_tokens: int | None = None) -> tuple[int, str]:
    body = {
        "model": model,
        "messages": [{"role": "system", "content": PROMPT},
                     {"role": "user", "content": "Analyse this SmartSole session:\n" + json.dumps(payload, ensure_ascii=False)}],
        "temperature": settings.get("temperature", 0),  # 0 = most repeatable answers
        "max_tokens": max_tokens or settings.get("max_tokens", 4000),
    }
    if settings.get("reasoning_effort"):
        body["reasoning"] = {"effort": settings["reasoning_effort"]}
    req = urllib.request.Request(OPENROUTER_URL, data=json.dumps(body).encode(), method="POST",
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="replace")


def _short(text: str, n: int = 160) -> str:
    try:
        err = json.loads(text).get("error", {})
        text = err.get("message") or text
    except (ValueError, AttributeError):
        pass
    return " ".join(str(text).split())[:n]


def key_status() -> list[dict]:
    with _state_lock:
        now = time.time()
        return [{"key": i + 1, "current": i == _key_state["current"],
                 "unavailable": bool(_key_state["dead"].get(i) and _key_state["dead"][i][0] > now),
                 "reason": (_key_state["dead"].get(i) or (0, None))[1]} for i in range(len(api_keys()))]


def analyse(meta: dict, left: ParsedLog, right: ParsedLog, activity: dict) -> dict:
    keys = api_keys()
    if not keys:
        raise AIAnalysisError("AI analysis is not configured: set OPENROUTER_API_KEYS on the ML service.", [])
    settings = load_settings()
    models = settings["models"]
    payload = build_payload(meta, left, right, activity)
    started = time.time()
    budget = float(settings.get("total_budget_s", 150))
    attempts: list[dict] = []

    with _state_lock:  # go back to key 1 periodically: credit may have been topped up
        if _key_state["current"] and time.time() - _key_state["since"] > KEY_RETRY_AFTER_S:
            _key_state.update(current=0, since=time.time(), dead={})
        start_key = _key_state["current"]

    skip_s = float(settings.get("model_skip_s", 600))
    for model in models:
        with _state_lock:
            skipped = _model_skip.get(model)
        if skipped and skipped[0] > time.time():
            attempts.append({"model": model, "key": None, "status": "skipped",
                             "error": f"failed on every key in the last {int(skip_s // 60)} min ({skipped[1]})", "seconds": 0})
            continue
        key_order = list(range(start_key, len(keys))) + list(range(0, start_key))
        model_statuses = []
        for ki in key_order:
            with _state_lock:
                dead = _key_state["dead"].get(ki)
            if dead and dead[0] > time.time():
                continue
            remaining = budget - (time.time() - started)
            if remaining < 5:
                raise AIAnalysisError("AI analysis timed out before any model answered.", attempts)
            timeout = min(float(settings.get("request_timeout_s", 60)), remaining)
            t0 = time.time()
            try:
                status, text = _call(model, keys[ki], payload, settings, timeout)
                afford = _affordable_tokens(status, text)
                if afford:  # key is low on credit: one retry with the max_tokens it can still pay for
                    attempts.append({"model": model, "key": ki + 1, "status": f"HTTP {status}",
                                     "error": f"low credit, retrying with max_tokens={afford}",
                                     "seconds": round(time.time() - t0, 1)})
                    t0 = time.time()
                    status, text = _call(model, keys[ki], payload, settings, timeout, max_tokens=afford)
            except (TimeoutError, OSError) as e:  # network error or timeout -> next model
                attempts.append({"model": model, "key": ki + 1, "status": "timeout/network", "error": str(e)[:120],
                                 "seconds": round(time.time() - t0, 1)})
                break
            took = round(time.time() - t0, 1)
            if status == 200:
                try:
                    data = json.loads(text)
                    if "error" in data and not data.get("choices"):
                        raise ValueError(_short(text))
                    msg = (data.get("choices") or [{}])[0].get("message") or {}
                    result = _parse_answer(msg.get("content") or "")
                except (ValueError, KeyError, IndexError, TypeError) as e:
                    attempts.append({"model": model, "key": ki + 1, "status": "bad answer", "error": str(e)[:160],
                                     "seconds": took})
                    break  # this model's answer is unusable -> next model, same key
                attempts.append({"model": model, "key": ki + 1, "status": "ok", "seconds": took})
                with _state_lock:
                    if _key_state["current"] != ki:
                        _key_state.update(current=ki, since=time.time())
                usage = data.get("usage") or {}
                return {"result": result, "model": data.get("model") or model, "requestedModel": model,
                        "keyNumber": ki + 1, "attempts": attempts, "seconds": round(time.time() - started, 1),
                        "tokens": {"prompt": usage.get("prompt_tokens"), "completion": usage.get("completion_tokens")}}
            kind = _classify(status, text)
            model_statuses.append(status)
            attempts.append({"model": model, "key": ki + 1, "status": f"HTTP {status}", "error": _short(text),
                             "seconds": took})
            if kind == "key":
                if status in (401, 403):  # invalid / disabled key: skip it for a while
                    with _state_lock:
                        _key_state["dead"][ki] = (time.time() + KEY_RETRY_AFTER_S, f"HTTP {status}")
                with _state_lock:  # move the "current key" on so later requests start with the next one
                    if _key_state["current"] == ki and ki + 1 < len(keys):
                        _key_state.update(current=ki + 1, since=time.time())
                log.warning("AI analysis: key %d failed on %s (HTTP %s); trying the next key.", ki + 1, model, status)
                continue  # same model, next key
            log.warning("AI analysis: %s failed (HTTP %s); trying the next model.", model, status)
            if status == 404:  # model not routable for this account: skip it for a while
                with _state_lock:
                    _model_skip[model] = (time.time() + skip_s, "HTTP 404 no endpoint")
            break  # model problem -> next model
        else:
            if model_statuses and len(model_statuses) == len(key_order):  # failed on every key
                with _state_lock:
                    _model_skip[model] = (time.time() + skip_s, f"HTTP {model_statuses[-1]} on all keys")
    raise AIAnalysisError(f"All {len(models)} AI models failed (see attempts).", attempts)
