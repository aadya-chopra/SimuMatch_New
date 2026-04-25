"""
event_lookup_agent.py
---------------------
Orchestrates event discovery for a given athlete profile.

Flow:
  1. Try LLM-based lookup (Groq / Llama) — returns goal + feeder events
  2. Fall back to TheSportsDB API + CSV if LLM is unavailable

Key design choices:
  - filter_by_goal_event is a SOFT SORT, not a hard filter.
    Feeder events and stepping stones are preserved; goal events just
    surface first.
  - filter_by_location is continent-aware when location_mode = "Same continent".
  - goal_event and experience_level are forwarded to the LLM so the prompt
    can calibrate difficulty and event mix.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

from src.agents.event_lookup_fallback import fallback_event_lookup
from src.agents.event_lookup_llm import llm_event_lookup
from src.agents.event_validation import normalize_validate_events_df

# ---------------------------------------------------------------------------
# Continent mapping (used for "Same continent" location mode)
# ---------------------------------------------------------------------------

_CONTINENT_REGIONS: dict[str, list[str]] = {
    "asia": [
        "japan",
        "china",
        "korea",
        "taiwan",
        "thailand",
        "singapore",
        "malaysia",
        "indonesia",
        "philippines",
        "vietnam",
        "india",
        "hong kong",
        "cambodia",
        "myanmar",
        "nepal",
        "sri lanka",
        "bangladesh",
        "pakistan",
        "kazakhstan",
        "uzbekistan",
        "mongolia",
    ],
    "europe": [
        "france",
        "germany",
        "united kingdom",
        "uk",
        "spain",
        "italy",
        "netherlands",
        "belgium",
        "switzerland",
        "austria",
        "sweden",
        "norway",
        "denmark",
        "finland",
        "portugal",
        "poland",
        "czech",
        "slovakia",
        "hungary",
        "romania",
        "bulgaria",
        "greece",
        "croatia",
        "serbia",
        "ireland",
        "scotland",
        "wales",
        "england",
    ],
    "north_america": [
        "usa",
        "united states",
        "canada",
        "mexico",
        "cuba",
        "puerto rico",
        "costa rica",
        "panama",
    ],
    "south_america": [
        "brazil",
        "argentina",
        "chile",
        "colombia",
        "peru",
        "venezuela",
        "ecuador",
        "uruguay",
        "bolivia",
    ],
    "oceania": [
        "australia",
        "new zealand",
        "fiji",
        "papua new guinea",
    ],
    "africa": [
        "south africa",
        "kenya",
        "ethiopia",
        "nigeria",
        "egypt",
        "morocco",
        "tanzania",
        "ghana",
        "zimbabwe",
    ],
    "middle_east": [
        "uae",
        "dubai",
        "abu dhabi",
        "qatar",
        "bahrain",
        "saudi arabia",
        "oman",
        "jordan",
        "israel",
    ],
}


def _get_continent(location: str) -> str:
    """Best-effort continent lookup from a free-text location string."""
    loc = str(location or "").lower()
    if not loc:
        return "unknown"
    for continent, countries in _CONTINENT_REGIONS.items():
        if any(c in loc for c in countries):
            return continent
    return "unknown"


# ---------------------------------------------------------------------------
# Professional / spectator event removal
# ---------------------------------------------------------------------------

_BANNED_NAMES = [
    "tour de france",
    "tour of flanders",
    "giro d'italia",
    "la vuelta",
    "vuelta a espana",
    "uci world tour",
    "olympics",
    "olympic games",
    "paralympics",
    "world championship",
    "fifa world cup",
    "nba finals",
    "nfl super bowl",
    "premier league",
    "champions league",
]

_BANNED_LEAGUES = ["mlb", "nba", "nfl", "nhl", "afl", "uci world tour"]
_BANNED_SPORTS = ["baseball", "basketball", "american football", "rugby league"]


def remove_pro_events(df: pd.DataFrame) -> pd.DataFrame:
    """Remove professional-only or spectator-only events."""
    if df is None or df.empty:
        return df

    mask_name = ~df["event_name"].str.lower().str.contains(
        "|".join(_BANNED_NAMES), na=False, regex=True
    )
    mask_league = ~df["league"].str.lower().str.contains(
        "|".join(_BANNED_LEAGUES), na=False, regex=True
    )
    mask_sport = ~df["sport"].str.lower().str.contains(
        "|".join(_BANNED_SPORTS), na=False, regex=True
    )

    return df[mask_name & mask_league & mask_sport].copy()


# ---------------------------------------------------------------------------
# Goal-event SOFT SORT
# (replaces the old hard filter that removed feeder events)
# ---------------------------------------------------------------------------


def _goal_priority(row: pd.Series, goal_event: Optional[str]) -> int:
    """
    Returns a sort key:
      0 → goal_event
      1 → stepping_stone
      2 → feeder_event
      3 → other / uncategorised
    """
    cat = str(row.get("event_category", "")).lower().strip()
    if cat == "goal_event":
        return 0
    if cat == "stepping_stone":
        return 1
    if cat == "feeder_event":
        return 2

    # Fallback: infer from event name / sport if LLM didn't categorise
    if goal_event:
        goal_lower = str(goal_event).lower()
        name_lower = str(row.get("event_name", "")).lower()
        sport_lower = str(row.get("sport", "")).lower()

        goal_kw_map = {
            "ironman": ["ironman", "full ironman"],
            "half ironman": ["70.3", "half ironman"],
            "olympic triathlon": ["olympic triathlon"],
            "sprint triathlon": ["sprint triathlon"],
            "marathon": ["marathon"],
        }
        for goal_key, kws in goal_kw_map.items():
            if goal_key in goal_lower:
                if any(kw in name_lower for kw in kws):
                    return 0  # inferred goal_event
                if "triathlon" in sport_lower and any(
                    g in goal_lower for g in ["ironman", "triathlon"]
                ):
                    return 1  # inferred stepping stone

        if sport_lower in ["running", "cycling", "swimming", "triathlon"]:
            return 2  # inferred feeder

    return 3


def filter_by_goal_event(df: pd.DataFrame, goal_event: Optional[str]) -> pd.DataFrame:
    """
    Soft-sort events so that goal events surface first, followed by stepping
    stones, then feeders. Does NOT remove any rows.
    """
    if df is None or df.empty:
        return df

    df = df.copy()
    df["_goal_priority"] = df.apply(lambda row: _goal_priority(row, goal_event), axis=1)
    df = df.sort_values("_goal_priority", kind="stable").reset_index(drop=True)
    return df.drop(columns=["_goal_priority"])


# ---------------------------------------------------------------------------
# Location filter (continent-aware)
# ---------------------------------------------------------------------------


def filter_by_location(
    df: pd.DataFrame,
    location: Optional[str],
    location_mode: Optional[str],
) -> pd.DataFrame:
    """
    Filter events by location preference.

    Modes:
      "Global events"       → no filtering
      "Preferred country only" → keep only events whose location contains
                                  the athlete's location string; fall back
                                  to all if fewer than 3 survive
      "Same continent"      → keep only events on the same continent;
                               fall back to all if fewer than 3 survive
    """
    if df is None or df.empty:
        return df

    if not location or location_mode == "Global events":
        return df

    if location_mode == "Preferred country only":
        filtered = df[df["location"].str.contains(str(location), case=False, na=False)]
        if len(filtered) >= 3:
            return filtered.reset_index(drop=True)
        # Soft fallback — too few country-only results
        print(
            f"DEBUG [filter_by_location]: fewer than 3 '{location}' events; "
            "returning all events"
        )
        return df

    if location_mode == "Same continent":
        athlete_continent = _get_continent(location)
        if athlete_continent == "unknown":
            print(
                f"DEBUG [filter_by_location]: cannot determine continent for "
                f"'{location}'; skipping continent filter"
            )
            return df

        same_continent = df[
            df["location"].apply(lambda loc: _get_continent(loc) == athlete_continent)
        ]
        if len(same_continent) >= 3:
            return same_continent.reset_index(drop=True)

        print(
            f"DEBUG [filter_by_location]: fewer than 3 events in {athlete_continent}; "
            "returning all events"
        )
        return df

    return df


# ---------------------------------------------------------------------------
# Main orchestration function
# ---------------------------------------------------------------------------


def event_lookup_agent(
    profile_row,
    primary_sports,
    gender: Optional[str] = None,
    location: Optional[str] = None,
    location_mode: Optional[str] = None,
    time_horizon: str = "Any time",
    llm=None,
) -> pd.DataFrame:
    """
    Discover upcoming endurance events for an athlete.

    Priority:
      1. LLM lookup (Groq / Llama)  — richest results, goal + feeder mix
      2. Fallback lookup (TheSportsDB API / CSV)

    Both paths apply:
      - Professional event removal
      - Soft goal-event sort
      - Location filtering
      - Normalisation + validation (dates, distances, reliability)
    """
    print("DEBUG [event_lookup_agent]: called")

    # ── Extract all relevant fields from profile ──────────────────────────────
    location = profile_row.get("location") or None
    location_mode = str(profile_row.get("location_mode") or "Global events")
    goal_event = profile_row.get("goal_event") or None
    experience_level = str(profile_row.get("experience_level") or "intermediate")

    print(
        f"DEBUG [event_lookup_agent]: goal={goal_event!r}  "
        f"exp={experience_level!r}  loc={location!r}  mode={location_mode!r}"
    )

    # ─────────────────────────────────────────────────────────────────────────
    # 1️⃣  Try LLM first
    # ─────────────────────────────────────────────────────────────────────────
    llm_df = llm_event_lookup(
        primary_sports=primary_sports,
        gender=gender,
        location=location,
        location_mode=location_mode,  # forwarded to prompt
        goal_event=goal_event,  # NEW — drives event_category mix
        experience_level=experience_level,  # NEW — calibrates difficulty
        time_horizon=time_horizon,
        llm=llm,
    )

    if llm_df is not None and not llm_df.empty:
        print(f"DEBUG [event_lookup_agent]: LLM returned {len(llm_df)} events")

        llm_df = remove_pro_events(llm_df)
        llm_df = filter_by_goal_event(llm_df, goal_event)  # soft sort only
        llm_df = filter_by_location(llm_df, location, location_mode)
        llm_df = normalize_validate_events_df(
            llm_df,
            time_horizon=time_horizon,
            grace_days=14,
        )
        if not llm_df.empty:
            return llm_df.reset_index(drop=True)

        print(
            "DEBUG [event_lookup_agent]: LLM events were all filtered out; falling back"
        )

    # ─────────────────────────────────────────────────────────────────────────
    # 2️⃣  Fallback: TheSportsDB API / CSV
    # ─────────────────────────────────────────────────────────────────────────
    print("DEBUG [event_lookup_agent]: using fallback event source")

    fallback_df = fallback_event_lookup(
        primary_sports=primary_sports,
        gender=gender,
    )

    if fallback_df is None or fallback_df.empty:
        print("DEBUG [event_lookup_agent]: fallback also returned nothing")
        return pd.DataFrame()

    fallback_df = remove_pro_events(fallback_df)
    fallback_df = filter_by_goal_event(fallback_df, goal_event)
    fallback_df = filter_by_location(fallback_df, location, location_mode)
    fallback_df = normalize_validate_events_df(
        fallback_df,
        time_horizon=time_horizon,
        grace_days=14,
    )

    return fallback_df.reset_index(drop=True)
