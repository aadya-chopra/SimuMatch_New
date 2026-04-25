from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Iterable, Optional, Tuple

import pandas as pd


@dataclass(frozen=True)
class TimeHorizonWindow:
    start: pd.Timestamp
    end: Optional[pd.Timestamp]  # None means open-ended


def _clean_str(x) -> str:
    if x is None:
        return ""
    s = str(x).strip()
    return s


def _normalize_sport(s: str) -> str:
    s = _clean_str(s).lower()
    if not s:
        return ""
    # keep downstream scoring expectations (compute_sport_match_score uses lower-case intent strings)
    if "tri" in s:
        return "triathlon"
    if "run" in s or "marathon" in s or "half" in s:
        return "running"
    if "cycl" in s or "bike" in s:
        return "cycling"
    if "swim" in s:
        return "swimming"
    return s


def _parse_location_parts(location: str) -> Tuple[str, str]:
    """
    Best-effort: split "City, Country" into (city, country).
    If only one token, treat it as country/region.
    """
    loc = _clean_str(location)
    if not loc:
        return "", ""
    parts = [p.strip() for p in re.split(r"\s*,\s*", loc) if p.strip()]
    if len(parts) >= 2:
        return parts[0], parts[-1]
    return "", parts[0]


def _extract_distances_km(
    event_name: str, description: str, sport: str
) -> Tuple[float, float, float, str]:
    """
    Best-effort distance extraction from free-text fields.
    Returns (swim_km, bike_km, run_km, distance_label).

    Notes:
    - This is heuristic and should be treated as a soft signal.
    - For triathlon we try to parse patterns like "3.8km swim, 180km bike, 42.2km run".
    - For running we parse marathon/half keywords and/or "XX km" patterns.
    """
    text = f"{_clean_str(event_name)} {_clean_str(description)}".lower()
    sp = _clean_str(sport).lower()

    # Defaults
    swim_km = 0.0
    bike_km = 0.0
    run_km = 0.0
    label = ""

    # Common canonical distances
    if "ironman 70.3" in text or "70.3" in text or "half ironman" in text:
        return 1.9, 90.0, 21.1, "70.3"
    if "ironman" in text or "full ironman" in text:
        # Avoid accidentally classifying "Ironman 70.3" already handled above
        return 3.8, 180.0, 42.2, "Ironman"

    # Triathlon explicit parsing
    if "triathlon" in text or sp == "triathlon":
        # Capture "Xkm swim", "X km bike", "Xkm run"
        def first_km(keyword: str) -> float:
            m = re.search(rf"(\d+(?:\.\d+)?)\s*(km|k)\s*{keyword}", text)
            if m:
                return float(m.group(1))
            m = re.search(rf"{keyword}\s*(\d+(?:\.\d+)?)\s*(km|k)", text)
            if m:
                return float(m.group(1))
            return 0.0

        swim_km = first_km("swim")
        bike_km = first_km("bike|cycle")
        run_km = first_km("run")

        # If still missing, infer by common triathlon labels
        if "olympic" in text:
            swim_km = swim_km or 1.5
            bike_km = bike_km or 40.0
            run_km = run_km or 10.0
            label = "Olympic"
        elif "sprint" in text:
            swim_km = swim_km or 0.75
            bike_km = bike_km or 20.0
            run_km = run_km or 5.0
            label = "Sprint"
        else:
            label = "Triathlon"

        return swim_km, bike_km, run_km, label

    # Running parsing
    if sp == "running" or "marathon" in text or "half marathon" in text:
        if "half marathon" in text or "21.1" in text:
            return 0.0, 0.0, 21.1, "Half Marathon"
        if "marathon" in text or "42.2" in text:
            return 0.0, 0.0, 42.2, "Marathon"

        # Generic "XX km" extraction - take the largest km as run distance
        kms = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*(?:km|k)\b", text)]
        if kms:
            run_km = max(kms)
            label = f"{run_km:g} km"
        return 0.0, 0.0, run_km, label

    # Cycling (rarely needed, but keep for completeness)
    if sp == "cycling":
        kms = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*(?:km|k)\b", text)]
        if kms:
            bike_km = max(kms)
            label = f"{bike_km:g} km"
        return 0.0, bike_km, 0.0, label

    # Swimming
    if sp == "swimming":
        # Sometimes swimming distances are in meters
        m_m = re.findall(r"(\d{3,5})\s*m\b", text)
        if m_m:
            swim_km = max(int(x) for x in m_m) / 1000.0
            label = f"{swim_km:g} km"
            return swim_km, 0.0, 0.0, label
        kms = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*(?:km|k)\b", text)]
        if kms:
            swim_km = max(kms)
            label = f"{swim_km:g} km"
        return swim_km, 0.0, 0.0, label

    return swim_km, bike_km, run_km, label


def time_horizon_window(time_horizon: str, grace_days: int = 14) -> TimeHorizonWindow:
    """
    Returns an inclusive [start, end] window for filtering events.
    Grace window applies on the upper bound (end), not the lower bound.
    """
    today = pd.Timestamp.today().normalize()
    start = today
    th = _clean_str(time_horizon)

    if th == "Within 3 months":
        end = today + pd.DateOffset(months=3) + pd.Timedelta(days=grace_days)
    elif th == "Within 6 months":
        end = today + pd.DateOffset(months=6) + pd.Timedelta(days=grace_days)
    elif th == "Within 1 year":
        end = today + pd.DateOffset(years=1) + pd.Timedelta(days=grace_days)
    elif th == "More than 1 year":
        # open-ended, but start is after (1 year - grace) so that borderline dates aren't excluded
        start = today + pd.DateOffset(years=1) - pd.Timedelta(days=grace_days)
        end = None
    else:
        end = None  # Any time

    return TimeHorizonWindow(start=start, end=end)


def _compute_reliability_score(row: pd.Series) -> float:
    """
    A simple completeness-based reliability score in [0, 1].
    This is NOT model confidence; it's a data quality signal.
    """
    fields = [
        "event_name",
        "sport",
        "league",
        "date",
        "location",
        "description",
        "source_url",
        "registration_url",
        "country",
        "city",
    ]
    present = 0
    total = len(fields)
    for f in fields:
        v = row.get(f, None)
        if f == "date":
            if pd.notna(v):
                present += 1
        else:
            if isinstance(v, str):
                if v.strip():
                    present += 1
            elif pd.notna(v):
                present += 1
    return round(present / total, 3)


def normalize_validate_events_df(
    df: pd.DataFrame,
    *,
    time_horizon: str = "Any time",
    grace_days: int = 14,
) -> pd.DataFrame:
    """
    Normalize columns, validate basic fields, apply time filtering, dedupe, and attach reliability.
    Returns a cleaned DataFrame (may be empty).
    """
    if df is None or df.empty:
        return pd.DataFrame()

    out = df.copy()

    # Ensure baseline columns exist
    for col in [
        "event_name",
        "sport",
        "league",
        "date",
        "location",
        "description",
        "source_url",
        "registration_url",
    ]:
        if col not in out.columns:
            out[col] = ""

    # Preserve event_category if present (tagged by LLM); default to empty string
    if "event_category" not in out.columns:
        out["event_category"] = ""

    # Normalize strings
    out["event_name"] = out["event_name"].map(_clean_str)
    out["league"] = out["league"].map(_clean_str)
    out["location"] = out["location"].map(_clean_str)
    out["description"] = out["description"].map(_clean_str)
    out["source_url"] = out["source_url"].map(_clean_str)
    out["registration_url"] = out["registration_url"].map(_clean_str)

    # Sanitise event_category — accept only known values; remap synonyms
    _VALID_CATS = {"goal_event", "stepping_stone", "feeder_event"}

    def _sanitise_cat(val) -> str:
        v = _clean_str(val).lower()
        if v in _VALID_CATS:
            return v
        if any(kw in v for kw in ["goal", "target", "main"]):
            return "goal_event"
        if any(kw in v for kw in ["step", "stone", "shorter", "warm"]):
            return "stepping_stone"
        if v:  # non-empty but unknown → treat as feeder
            return "feeder_event"
        return ""  # truly empty — left for downstream to handle

    out["event_category"] = out["event_category"].apply(_sanitise_cat)

    # Normalize sport to your internal intent labels
    out["sport"] = out["sport"].map(_normalize_sport)

    # Date parsing
    out["date"] = pd.to_datetime(out["date"], errors="coerce")

    # Drop rows missing critical info
    out = out[out["event_name"].astype(str).str.len() > 0]
    out = out[out["sport"].astype(str).str.len() > 0]
    out = out[out["date"].notna()]

    if out.empty:
        return pd.DataFrame()

    # Remove past events (strictly after today)
    today = pd.Timestamp.today().normalize()
    out = out[out["date"] >= today]

    if out.empty:
        return pd.DataFrame()

    # Location parts
    cities = []
    countries = []
    for loc in out["location"].tolist():
        cty, ctry = _parse_location_parts(loc)
        cities.append(cty)
        countries.append(ctry)
    out["city"] = cities
    out["country"] = countries

    # Distance extraction (soft signal)
    swim_kms = []
    bike_kms = []
    run_kms = []
    dist_labels = []
    for _, r in out.iterrows():
        s_km, b_km, r_km, lbl = _extract_distances_km(
            r.get("event_name", ""),
            r.get("description", ""),
            r.get("sport", ""),
        )
        swim_kms.append(float(s_km))
        bike_kms.append(float(b_km))
        run_kms.append(float(r_km))
        dist_labels.append(_clean_str(lbl))
    out["swim_km"] = swim_kms
    out["bike_km"] = bike_kms
    out["run_km"] = run_kms
    out["distance_label"] = dist_labels

    # Time horizon filter (+ grace)
    window = time_horizon_window(time_horizon, grace_days=grace_days)
    if window.end is None:
        out = out[out["date"] >= window.start]
    else:
        out = out[(out["date"] >= window.start) & (out["date"] <= window.end)]

    if out.empty:
        return pd.DataFrame()

    # Dedupe (best-effort)
    out["_dedupe_key"] = (
        out["event_name"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
        + "|"
        + out["date"].dt.strftime("%Y-%m-%d")
        + "|"
        + out["country"].str.lower().str.strip()
    )

    # Prefer rows with more URLs/description (more complete)
    out["_completeness"] = (
        (out["description"].str.len() > 0).astype(int)
        + (out["source_url"].str.len() > 0).astype(int)
        + (out["registration_url"].str.len() > 0).astype(int)
    )
    out = out.sort_values(["_dedupe_key", "_completeness"], ascending=[True, False])
    out = out.drop_duplicates(subset=["_dedupe_key"], keep="first").reset_index(
        drop=True
    )

    # Reliability score
    out["reliability_score"] = out.apply(_compute_reliability_score, axis=1)

    return out.drop(
        columns=["_dedupe_key", "_completeness"], errors="ignore"
    ).reset_index(drop=True)
