"""Robust parsing + quality checks for the smart-insole logs (one file per foot).

Two families of input are accepted and detected automatically:

1. **Terminal logs** (current firmware, saved from a Bluetooth serial-terminal app), e.g.

       22:48:45.458 ===== SMART SHOE =====
       22:48:45.497 Shoe Temp: 22.30 C
       22:48:45.497 Humidity: 63.66 %
       22:48:45.821 Skin/Object: 21.51 C
       22:48:45.821 IR Ambient: 21.47 C
       22:48:45.821 --- FSR RAW ADC ---
       22:48:45.821 FSR 1: 0          ... FSR 4: 0
       22:48:45.986 --- MOTION ---
       22:48:45.986 AX: -0.15 AY: -0.58 AZ: -0.89
       22:48:45.986 GX: 1.53 GY: -2.51 GZ: -1.57
       22:48:45.986 Acceleration: 1.07 g
       22:48:45.986 Steps Estimate: 4
       22:48:45.986 --------------------

   Any subset of these sensors may be present (the left shoe currently sends only FSR values).
   Every ``Label: number`` pair is read, so extra or re-ordered lines are fine; the file may be
   plain text or a CSV export (quoted cells, the time in its own column, etc.).

2. **Tables**, e.g. the legacy ``Time,P1_Toe,P2_Met,P3_Heel,P4_Mid,Temp,Hum`` format, or a CSV with
   headers such as ``FSR1..FSR4, Shoe Temp, Humidity, Skin/Object``.

Output: a DataFrame with the standard columns below (missing sensors are NaN) plus a quality report.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config

ZONES = ["toe", "met", "heel", "mid"]
EXTRA_COLS = ["temp", "rh", "skin_temp", "shoe_temp", "ir_ambient", "ax", "ay", "az", "gx", "gy", "gz", "accel", "steps"]
STD_COLS = ["t", *ZONES, *EXTRA_COLS]
TEMP_RANGE = (-10.0, 60.0)  # °C; anything outside is a sensor error, not a foot

_CLOCK = re.compile(r"^(\d{1,2}):(\d{2}):(\d{2}(?:[.,]\d+)?)$")
_LEAD_TS = re.compile(r"^\s*(?:\d{4}[-/.]\d{1,2}[-/.]\d{1,2}[ T]+)?(\d{1,2}):(\d{2}):(\d{2}(?:[.,]\d+)?)(?![\d:])\s*")
_PAIR = re.compile(
    r"([A-Za-z][A-Za-z0-9 /_.\-]*?)\s*[:=]\s*(-?\d+(?:\.\d+)?)"
    r"(?:\s*(?:°\s*[CF]|deg\s*C|[CF%g]|kPa|N|dps|deg/s)(?![A-Za-z0-9]))?"
)
_HEADER_LINE = re.compile(r"smart\s*shoe|={3,}.*={3,}", re.I)
_SEPARATOR = re.compile(r"^[-=_*~.\s]{5,}$")

# Normalised label -> standard column. Labels are lower-cased with non-alphanumerics removed.
_ALIASES = {
    "temp": {"temp", "temperature", "tmp", "celsius"},
    "shoe_temp": {"shoetemp", "shoetemperature", "boardtemp", "dhttemp", "insoletemp"},
    "rh": {"hum", "humidity", "rh", "relativehumidity", "moisture"},
    "skin_temp": {"skinobject", "skin", "skintemp", "skintemperature", "object", "objecttemp", "irobject",
                  "objtemp", "skinobjecttemp", "irskin"},
    "ir_ambient": {"irambient", "ambient", "ambienttemp", "irambienttemp"},
    "ax": {"ax", "accx", "accelx"}, "ay": {"ay", "accy", "accely"}, "az": {"az", "accz", "accelz"},
    "gx": {"gx", "gyrox"}, "gy": {"gy", "gyroy"}, "gz": {"gz", "gyroz"},
    "accel": {"acceleration", "accel", "acc", "accmag", "accelmag", "totalacceleration"},
    "steps": {"stepsestimate", "steps", "stepcount", "stepestimate", "step"},
    "time": {"time", "timestamp", "ts", "tms", "ms", "sec", "seconds", "datetime"},
}
_LOOKUP = {alias: col for col, aliases in _ALIASES.items() for alias in aliases}
_LEGACY_ZONE_HEADERS = {
    "toe": {"p1", "p1toe", "toe", "hallux", "gt", "greattoe"},
    "met": {"p2", "p2met", "met", "metatarsal", "forefoot", "mth", "1stmet"},
    "heel": {"p3", "p3heel", "heel", "calcaneus", "rearfoot", "calc"},
    "mid": {"p4", "p4mid", "mid", "midfoot", "arch", "5thmet"},
}
_FSR_KEY = re.compile(r"(?:fsr|force|pressure|sensor|adc)(\d{1,2})(?:raw|adc)?")


class SensorParseError(ValueError):
    pass


@dataclass
class ParsedLog:
    df: pd.DataFrame                    # STD_COLS; pressures in quality["pressure_unit"], temps °C, rh %
    quality: dict = field(default_factory=dict)


def _norm(label: str) -> str:
    return re.sub(r"[^a-z0-9]", "", label.lower())


def _fsr_zone(n: int) -> str | None:
    zones = config.FSR_ZONES
    return zones[n - 1] if 1 <= n <= len(zones) else None


def _map_label(label: str) -> str | None:
    key = _norm(label)
    m = _FSR_KEY.fullmatch(key)
    if m:
        return _fsr_zone(int(m.group(1)))
    return _LOOKUP.get(key)


def _clock_seconds(h: str, mi: str, s: str) -> float:
    return int(h) * 3600 + int(mi) * 60 + float(s.replace(",", "."))


def _parse_time(token: str) -> float | None:
    m = _CLOCK.match(token)
    if m:
        return _clock_seconds(*m.groups())
    if "T" in token or "-" in token[1:]:
        try:
            ts = pd.Timestamp(token)
            return ts.hour * 3600 + ts.minute * 60 + ts.second + ts.microsecond / 1e6
        except (ValueError, TypeError):
            return None
    try:
        return float(token)
    except ValueError:
        return None


def _clean_line(raw: str) -> str:
    line = raw.replace("﻿", "").replace("\x00", "").strip()
    line = line.replace('"', " ").replace("'", " ")
    # Decimal commas from phones in European locales ("Humidity: 63,66 %") -> "63.66". The lookahead
    # keeps "FSR 1: 812,22:48:46" (a value followed by a time column) intact.
    line = re.sub(r"(:\s*-?\d+),(\d+)(?![\d:])", r"\1.\2", line)
    # CSV exports put the time and the message in separate cells: rejoin them with spaces.
    line = re.sub(r"\s*[,;\t]\s*", " ", line)
    return re.sub(r"\s+", " ", line).strip()


def _split_lines(text: str) -> list[str]:
    return [ln for ln in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]


# --- format 1: terminal logs ---------------------------------------------------------------

def _looks_like_terminal(lines: list[str]) -> bool:
    hits = 0
    for raw in lines[:600]:
        line = _clean_line(raw)
        if _HEADER_LINE.search(line):
            hits += 1
            continue
        m = _LEAD_TS.match(line)
        msg = line[m.end():] if m else line
        if any(_map_label(lbl) in ZONES for lbl, _ in _PAIR.findall(msg)):
            hits += 1
        if hits >= 3:
            return True
    return False


def _parse_terminal(lines: list[str]) -> tuple[pd.DataFrame, dict]:
    records: list[tuple[float | None, dict]] = []
    cur: dict[str, float] = {}
    cur_t: float | None = None
    unknown: set[str] = set()

    def flush():
        nonlocal cur, cur_t
        if cur:
            records.append((cur_t, cur))
        cur, cur_t = {}, None

    for raw in lines:
        line = _clean_line(raw)
        if not line:
            continue
        m = _LEAD_TS.match(line)
        ts = _clock_seconds(*m.groups()) if m else None
        msg = line[m.end():].strip() if m else line
        if not msg:
            continue
        if _HEADER_LINE.search(msg):
            flush()
            cur_t = ts
            continue
        if _SEPARATOR.match(msg):
            flush()
            continue
        for label, value in _PAIR.findall(msg):
            col = _map_label(label)
            if col is None or col == "time":
                unknown.add(label.strip())
                continue
            if col in cur:  # a repeated label means a new reading started (logs without headers)
                flush()
            if cur_t is None:
                cur_t = ts
            cur[col] = float(value)
    flush()

    rows = [{"t": np.nan if t is None else t, **vals} for t, vals in records]
    df = pd.DataFrame(rows).reindex(columns=STD_COLS)
    info = {"format": "terminal log", "pressure_unit": "adc",
            "ignored_labels": sorted(unknown)[:20], "has_time": bool(df["t"].notna().mean() > 0.9) if len(df) else False}
    return df, info


# --- format 2: tables ----------------------------------------------------------------------

def _delimiter(header: str) -> re.Pattern:
    for d in (",", ";", "\t"):
        if d in header:
            return re.compile(r"\s*" + re.escape(d) + r"\s*")
    return re.compile(r"\s+")


def _map_table_header(cells: list[str]) -> tuple[dict[str, int], bool] | None:
    mapping: dict[str, int] = {}
    fsr_style = False
    for idx, cell in enumerate(cells):
        key = _norm(cell)
        col = None
        m = _FSR_KEY.fullmatch(key)
        if m:
            col, fsr_style = _fsr_zone(int(m.group(1))), True
        else:
            for zone, names in _LEGACY_ZONE_HEADERS.items():
                if key in names or any(key.startswith(n) for n in names if len(n) > 2):
                    col = zone
                    break
            if col is None:
                col = _LOOKUP.get(key)
                if col is None:  # tolerate decorated names such as "Temp_C" or "Hum_%"
                    for alias, target in _LOOKUP.items():
                        if len(alias) > 2 and key.startswith(alias):
                            col = target
                            break
        if col and col not in mapping:
            mapping[col] = idx
    if not set(ZONES).issubset(mapping):
        return None
    return mapping, fsr_style


def _parse_table(lines: list[str]) -> tuple[pd.DataFrame, dict]:
    lines = [ln.replace("﻿", "").strip() for ln in lines]
    lines = [ln for ln in lines if ln and not ln.startswith("#")]
    if not lines:
        raise SensorParseError("File has no data rows.")
    split = _delimiter(lines[0])
    first = [c.strip().strip('"') for c in split.split(lines[0])]
    header = None
    if any(re.search(r"[A-Za-z]", c) and _parse_time(c) is None for c in first):
        header = _map_table_header(first)
        lines = lines[1:]

    rows, skipped, has_time = [], 0, True
    for ln in lines:
        cells = [c.strip().strip('"') for c in split.split(ln) if c.strip() != ""]
        try:
            if header:
                mapping, _ = header
                row = {col: float(cells[i]) for col, i in mapping.items() if col != "time" and i < len(cells)}
                if not set(ZONES).issubset(row):
                    raise ValueError
                row["t"] = _parse_time(cells[mapping["time"]]) if "time" in mapping and mapping["time"] < len(cells) else None
                has_time = has_time and "time" in mapping
            elif len(cells) >= 7:
                row = dict(zip(["toe", "met", "heel", "mid", "temp", "rh"], map(float, cells[1:7])))
                row["t"] = _parse_time(cells[0])
            elif len(cells) == 6:
                row = dict(zip(["toe", "met", "heel", "mid", "temp", "rh"], map(float, cells)))
                row["t"], has_time = None, False
            else:
                raise ValueError
        except (ValueError, IndexError):
            skipped += 1
            continue
        rows.append(row)

    df = pd.DataFrame(rows).reindex(columns=STD_COLS)
    fsr_style = bool(header and header[1])
    if not fsr_style:  # legacy firmware: 1.00 == 100 kPa
        df[ZONES] = df[ZONES] * config.PRESSURE_SCALE
    info = {"format": "table", "pressure_unit": "adc" if fsr_style else "kPa", "skipped_rows": skipped,
            "has_time": has_time and bool(df["t"].notna().mean() > 0.9) if len(df) else False}
    return df, info


# --- public entry point --------------------------------------------------------------------

def parse_sensor_csv(text: str) -> ParsedLog:
    if not text or not text.strip():
        raise SensorParseError("File is empty.")
    lines = _split_lines(text)
    terminal = _looks_like_terminal(lines)
    df, info = _parse_terminal(lines) if terminal else _parse_table(lines)

    df = df.dropna(subset=ZONES, how="all").reset_index(drop=True)
    min_rows = 3 if terminal else 10
    if len(df) < min_rows:
        raise SensorParseError(
            f"Only {len(df)} readings with FSR/pressure values were found (need at least {min_rows}). "
            "Upload the shoe's terminal log (lines like 'FSR 1: 812') or a table with "
            "Time, P1_Toe, P2_Met, P3_Heel, P4_Mid, Temp, Hum."
        )

    # Sensor-error values become missing instead of skewing the statistics: a disconnected
    # temperature probe reads -127 °C, and a Bluetooth glitch can merge digits into an ADC value
    # far beyond the 12-bit range.
    sanity: list[str] = []
    temp_cols = ["temp", "skin_temp", "shoe_temp", "ir_ambient"]
    bad = df[temp_cols].lt(TEMP_RANGE[0]) | df[temp_cols].gt(TEMP_RANGE[1])
    if bad.any().any():
        sanity.append(f"{int(bad.sum().sum())} temperature reading(s) outside {TEMP_RANGE[0]:g} to {TEMP_RANGE[1]:g} °C "
                      "ignored (sensor error, e.g. -127 °C = probe disconnected).")
        df[temp_cols] = df[temp_cols].mask(bad)
    bad_rh = df["rh"].lt(0) | df["rh"].gt(100)
    if bad_rh.any():
        sanity.append(f"{int(bad_rh.sum())} humidity reading(s) outside 0-100 % ignored (sensor error).")
        df["rh"] = df["rh"].mask(bad_rh)
    if info["pressure_unit"] == "adc":
        bad_adc = df[ZONES].lt(0) | df[ZONES].gt(config.ADC_MAX)
        if bad_adc.any().any():
            sanity.append(f"{int(bad_adc.sum().sum())} FSR value(s) outside 0-{config.ADC_MAX} ignored "
                          "(corrupted reading, e.g. digits merged by a Bluetooth glitch).")
            df[ZONES] = df[ZONES].mask(bad_adc)

    # Final temperature column: skin (IR object) > generic temp > shoe/board temperature.
    df["temp"] = df["skin_temp"].combine_first(df["temp"]).combine_first(df["shoe_temp"])

    # --- time axis -------------------------------------------------------------------------
    t = df["t"].to_numpy(dtype=float)
    time_ok = info.get("has_time", False) and np.isfinite(t).mean() > 0.9
    default_dt = 3.0 if terminal else 1.0 / config.DEFAULT_SAMPLING_HZ
    if time_ok:
        t = pd.Series(t).interpolate(limit_direction="both").to_numpy()
        # Midnight rollover: every reading after 00:00 (not just the first) moves one day on.
        t = t + 86400 * np.cumsum(np.diff(t, prepend=t[0]) < -43000)
        t = np.maximum.accumulate(t)
        if len(t) > 1 and np.median(np.diff(t)) >= 20 and not terminal:  # milliseconds -> seconds
            t = t / 1000.0
        t = t - t[0]
        if len(t) < 2 or np.median(np.diff(t)) <= 0:
            time_ok = False
    if not time_ok:
        t = np.arange(len(df)) * default_dt
    df["t"] = t
    duration = float(t[-1] - t[0]) if len(t) > 1 else 0.0
    hz = (len(df) - 1) / duration if duration > 0 else 1.0 / default_dt

    # --- quality report --------------------------------------------------------------------
    warnings: list[str] = list(sanity)
    if info.get("skipped_rows"):
        warnings.append(f"{info['skipped_rows']} malformed row(s) skipped.")
    if not time_ok:
        warnings.append(f"No usable timestamps; assumed one reading every {default_dt:g} s.")
    if duration < 30 and terminal:
        warnings.append(f"Recording is short ({duration:.0f} s, {len(df)} readings). 2-5 minutes of walking gives more reliable results.")
    elif duration < 10 and not terminal:
        warnings.append(f"Recording is short ({duration:.1f}s). 60s+ of walking/standing gives more reliable features.")

    zero_zones, missing_zones = [], []
    for zone in ZONES:
        col = df[zone]
        if col.isna().all():
            missing_zones.append(zone)
            continue
        if (col < 0).any():
            warnings.append(f"{zone}: {(col < 0).sum()} negative pressure value(s) clipped to 0.")
        if (col.fillna(0) == 0).all():
            zero_zones.append(zone)
        elif col.std() < 1e-6 and len(col) > 20:
            warnings.append(f"{zone}: sensor value never changes ({col.iloc[0]:g}) - check the sensor.")
    df[ZONES] = df[ZONES].clip(lower=0)
    if len(zero_zones) == len(ZONES):
        warnings.append("All FSR sensors read 0 for the whole recording: no foot load was detected. "
                        "Record while the shoe is worn and walking.")
    elif zero_zones:
        warnings.append(f"FSR at {', '.join(zero_zones)} read 0 for the whole recording (no load or sensor disconnected).")
    if missing_zones:
        warnings.append(f"No readings for {', '.join(missing_zones)} sensor(s).")

    has_temp = bool(df["temp"].notna().any())
    if not has_temp:
        warnings.append("No temperature readings in this log (this shoe may not have a temperature sensor).")
    else:
        cold = int(((df["temp"] < 15) | (df["temp"] > 45)).sum())
        if cold:
            warnings.append(f"temperature: {cold} value(s) outside 15-45 °C (unusual for skin or in-shoe air).")

    sensors = {
        "pressure": [z for z in ZONES if df[z].notna().any()],
        "skin_temp": bool(df["skin_temp"].notna().any()),
        "shoe_temp": bool(df["shoe_temp"].notna().any()),
        "temperature": has_temp,
        "humidity": bool(df["rh"].notna().any()),
        "motion": bool(df[["ax", "ay", "az", "accel"]].notna().any().any()),
        "steps": bool(df["steps"].notna().any()),
    }
    quality = {
        "format": info["format"],
        "pressure_unit": info["pressure_unit"],
        "rows": int(len(df)),
        "skipped_rows": int(info.get("skipped_rows", 0)),
        "duration_s": round(duration, 2),
        "sampling_hz": round(float(hz), 3),
        "has_time_column": bool(time_ok),
        "sensors": sensors,
        "warnings": warnings,
    }
    if info.get("ignored_labels"):
        quality["ignored_labels"] = info["ignored_labels"]
    return ParsedLog(df=df, quality=quality)
