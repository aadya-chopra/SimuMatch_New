"""
load_data.py  —  SimuMatch data-loading utilities
===================================================
Functions
---------
load_strava()                   – load real Strava CSV (raises if missing)
load_profile()                  – load athlete profile CSV (returns None if missing)
load_real_events()              – load pre-embedded real events
generate_synthetic_strava()     – build synthetic activities from profile fields
load_or_synthesise_strava()     – load real data OR fall back to synthetic
"""

import os
import sys

import numpy as np
import pandas as pd

# ── Path setup ─────────────────────────────────────────────────────────────────
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
SRC_PATH = os.path.join(ROOT, "src")
if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)

# ── Strava column schema (used when creating empty or synthetic DataFrames) ────
_STRAVA_COLS = [
    "id",
    "user_id",
    "strava_id",
    "name",
    "type",
    "distance",
    "moving_time",
    "total_elevation_gain",
    "start_date",
    "start_latlng",
    "average_speed",
    "max_speed",
    "average_heartrate",
    "max_heartrate",
    "average_cadence",
    "average_watts",
    "kilojoules",
    "suffer_score",
    "created_at",
    "updated_at",
]


# ── Existing loaders ───────────────────────────────────────────────────────────


def load_strava() -> pd.DataFrame:
    """Load the real Strava activities CSV. Raises FileNotFoundError if absent."""
    return pd.read_csv("data/user_input/strava_activities_rows.csv")


def load_profile():
    """Load the athlete profile CSV.  Returns None if the file is missing or empty."""
    path = "data/user_input/profiles_rows.csv"
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    if df.empty:
        return None
    return df.iloc[0]


def load_real_events() -> pd.DataFrame:
    """Load pre-embedded real events."""
    df = pd.read_csv("data/real_events/real_events_with_embeddings.csv")
    df["emb"] = list(
        np.load("data/real_events/real_event_vectors.npy", allow_pickle=True)
    )
    return df


# ── Synthetic Strava generator ─────────────────────────────────────────────────


def generate_synthetic_strava(profile_row) -> pd.DataFrame:
    """
    Build a realistic synthetic Strava-like activity DataFrame from profile fields.

    Respects:
      - primary_sport      → sport distribution (Run / Ride / Swim %)
      - weekly_training_hours → session frequency
      - swim / cycling / running experience (0–10) → speed + typical distance
      - experience_level   → overall intensity and HR baseline
      - longest_distance   → caps maximum session distance

    Returns a DataFrame with the same schema as a real Strava export.
    """
    rng = np.random.default_rng(
        seed=int(abs(hash(str(profile_row.get("name", "sim")))) % (2**31))
    )

    from datetime import datetime, timedelta

    # ── Extract profile fields ────────────────────────────────────────────────
    primary_sport = str(
        profile_row.get("primary_sport", "Running") or "Running"
    ).lower()
    weekly_hours = max(1.0, float(profile_row.get("weekly_training_hours", 5) or 5))
    longest_km = max(1.0, float(profile_row.get("longest_distance", 10) or 10))
    swim_exp = float(np.clip(profile_row.get("swim_experience", 3) or 3, 0, 10))
    cycle_exp = float(np.clip(profile_row.get("cycling_experience", 3) or 3, 0, 10))
    run_exp = float(np.clip(profile_row.get("running_experience", 3) or 3, 0, 10))
    exp_level = str(
        profile_row.get("experience_level", "Intermediate") or "Intermediate"
    ).lower()

    # ── Session count ─────────────────────────────────────────────────────────
    sessions_per_week = int(np.clip(weekly_hours / 1.25, 2, 7))
    n_weeks = 10  # 10 weeks of synthetic history
    total = sessions_per_week * n_weeks

    # ── Sport distribution ────────────────────────────────────────────────────
    if any(k in primary_sport for k in ("triathlon", "duathlon")):
        run_pct, ride_pct, swim_pct = 0.35, 0.40, 0.25
    elif "swim" in primary_sport:
        run_pct, ride_pct, swim_pct = 0.15, 0.10, 0.75
    elif any(k in primary_sport for k in ("cycl", "bik")):
        run_pct, ride_pct, swim_pct = 0.20, 0.65, 0.15
    elif "run" in primary_sport:
        run_pct, ride_pct, swim_pct = 0.70, 0.20, 0.10
    else:
        run_pct, ride_pct, swim_pct = 0.40, 0.40, 0.20

    n_run = round(total * run_pct)
    n_ride = round(total * ride_pct)
    n_swim = total - n_run - n_ride
    types_list = ["Run"] * n_run + ["Ride"] * n_ride + ["Swim"] * n_swim
    rng.shuffle(types_list)

    # ── Speed by experience (m/s) ─────────────────────────────────────────────
    # Linear interpolation: experience 0 → low speed, 10 → high speed
    def _spd(lo, hi, exp):
        return lo + (hi - lo) * (exp / 10.0)

    speeds = {
        "Run": _spd(1.8, 4.3, run_exp),  # ≈ 9:15 – 3:53 min/km
        "Ride": _spd(3.0, 9.5, cycle_exp),  # ≈ 10.8 – 34.2 km/h
        "Swim": _spd(0.45, 1.30, swim_exp),  # ≈ 3:42 – 1:17 min/100m
    }

    # ── Typical session distance (km) ─────────────────────────────────────────
    typical_dist = {
        "Run": float(np.clip(_spd(3, 18, run_exp), 0.5, longest_km * 0.70)),
        "Ride": float(np.clip(_spd(12, 90, cycle_exp), 2.0, longest_km * 3.0)),
        "Swim": float(np.clip(_spd(0.3, 4.0, swim_exp), 0.1, longest_km * 0.12)),
    }

    # ── HR baseline ───────────────────────────────────────────────────────────
    hr_base = 155 if "beg" in exp_level else 133 if "adv" in exp_level else 143

    # ── Date spread ───────────────────────────────────────────────────────────
    now = datetime.utcnow()
    start = now - timedelta(weeks=n_weeks)
    span_d = n_weeks * 7

    rows = []
    for i, act_type in enumerate(types_list):
        # Slightly irregular spacing so it looks natural
        day_off = int(i * span_d / total) + int(rng.integers(-1, 2))
        act_date = start + timedelta(days=int(np.clip(day_off, 0, span_d - 1)))

        base = typical_dist[act_type]
        dk = float(np.clip(rng.normal(base, base * 0.22), 0.3, base * 2.0))
        dm = dk * 1_000.0

        spd = speeds[act_type]
        spd_n = float(np.clip(rng.normal(spd, spd * 0.09), 0.3, spd * 1.5))
        dur_s = int(dm / spd_n)

        avg_hr = int(np.clip(rng.normal(hr_base, 9), 95, 190))
        max_hr = int(np.clip(avg_hr + rng.integers(12, 32), avg_hr + 5, 205))
        elev = float(np.clip(rng.normal(60, 40), 0, 400)) if act_type != "Swim" else 0.0

        rows.append(
            {
                "id": f"synthetic_{i:04d}",
                "user_id": "synthetic",
                "strava_id": i,
                "name": f"{act_type} {i + 1}",
                "type": act_type,
                "distance": round(dm, 1),
                "moving_time": dur_s,
                "total_elevation_gain": round(elev, 1),
                "start_date": act_date.strftime("%Y-%m-%d %H:%M:%S+00"),
                "start_latlng": None,
                "average_speed": round(spd_n, 4),
                "max_speed": round(spd_n * 1.25, 4),
                "average_heartrate": avg_hr,
                "max_heartrate": max_hr,
                "average_cadence": None,
                "average_watts": None,
                "kilojoules": None,
                "suffer_score": max(1, int((avg_hr - 110) / 4)),
                "created_at": act_date.strftime("%Y-%m-%d %H:%M:%S+00"),
                "updated_at": act_date.strftime("%Y-%m-%d %H:%M:%S+00"),
            }
        )

    return pd.DataFrame(rows, columns=_STRAVA_COLS)


# ── Combined loader ────────────────────────────────────────────────────────────


def load_or_synthesise_strava(profile_row=None):
    """
    Returns ``(df, is_synthetic)`` where:

    * ``df``           – a valid Strava-schema DataFrame (never None)
    * ``is_synthetic`` – True when the data was generated from profile fields,
                         False when a real CSV was loaded

    Priority:
      1. Real CSV at ``data/user_input/strava_activities_rows.csv``
      2. Synthetic data from ``profile_row`` (if provided)
      3. Empty DataFrame with correct columns (last resort)
    """
    # 1. Try real file
    path = "data/user_input/strava_activities_rows.csv"
    if os.path.exists(path) and os.path.getsize(path) > 0:
        try:
            df = pd.read_csv(path)
            if not df.empty:
                return df, False
        except Exception:
            pass

    # 2. Synthesise from profile
    if profile_row is not None:
        df = generate_synthetic_strava(profile_row)
        return df, True

    # 3. Empty fallback
    return pd.DataFrame(columns=_STRAVA_COLS), False
