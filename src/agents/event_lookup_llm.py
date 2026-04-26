"""
event_lookup_llm.py
-------------------
Queries the Groq / Llama LLM to discover real-world upcoming endurance events
for a given athlete profile.

Returns a DataFrame with columns:
  event_name, sport, league, date, location, description,
  source_url, registration_url, event_category

event_category values (set by the LLM, validated here):
  goal_event    – directly matches the athlete's stated target
  stepping_stone – shorter / easier race toward the goal
  feeder_event  – individual discipline race to build fitness
"""

from __future__ import annotations

import json
import re
from datetime import date
from typing import List, Optional, Tuple

import pandas as pd

# ---------------------------------------------------------------------------
# JSON parsing helpers
# ---------------------------------------------------------------------------


def _safe_parse_llm_json(text: str) -> Optional[dict | list]:
    """
    Robustly extract JSON from LLM output that may include markdown fences,
    prose introductions, or trailing commentary.
    """
    if not text or not text.strip():
        return None

    try:
        # Strip markdown code fences (```json ... ``` or ``` ... ```)
        cleaned = re.sub(r"```(?:json)?", "", text, flags=re.IGNORECASE).strip()
        cleaned = re.sub(r"```", "", cleaned).strip()

        # Best case: the whole string is valid JSON
        try:
            return json.loads(cleaned)
        except Exception:
            pass

        # Fallback 1: largest JSON object
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except Exception:
                pass

        # Fallback 2: largest JSON array
        match = re.search(r"\[.*\]", cleaned, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except Exception:
                pass

        return None

    except Exception as exc:
        print("DEBUG: JSON parsing failed:", exc)
        return None


# ---------------------------------------------------------------------------
# Event-count helper
# ---------------------------------------------------------------------------

VALID_CATEGORIES = {"goal_event", "stepping_stone", "feeder_event"}


def _build_event_counts(
    goal_event: str, primary_sports: List[str]
) -> Tuple[int, int, int]:
    """
    Decide how many goal / stepping-stone / feeder events to request from
    the LLM, based on the athlete's goal type.

    Returns (goal_count, stepping_stone_count, feeder_count).
    """
    goal = str(goal_event).lower()

    # Triathlon / Ironman goal → rich feeder split across swim/bike/run
    if any(g in goal for g in ["ironman", "triathlon"]):
        return 5, 4, 9  # 18 total

    # Pure long running goal (marathon / ultra)
    if any(g in goal for g in ["marathon", "ultra"]):
        return 6, 4, 7  # 17 total

    # Short running goals (5K / 10K)
    if any(g in goal for g in ["5k", "10k", "5 km", "10 km", "10k run", "5k run"]):
        return 7, 4, 6  # 17 total — more goal events since 5K/10K races are plentiful

    # Open water swimming goals
    if any(g in goal for g in ["open water", "swim", "swimming"]):
        return 6, 3, 8  # 17 total — many swim distances + some run/bike feeders

    # Cycling goals (gran fondo / century ride)
    if any(g in goal for g in ["gran fondo", "century", "cycling"]):
        return 6, 3, 8  # 17 total — sportives + some run feeders for base fitness

    # Half marathon
    if "half marathon" in goal:
        return 6, 4, 7  # 17 total

    # Generic / unknown
    return 5, 4, 8  # 17 total


# ---------------------------------------------------------------------------
# Prompt builders
# ---------------------------------------------------------------------------


def _build_system_prompt(today: date, goal_event: str) -> str:
    return f"""You are a sports event discovery AI.
Return ONLY valid JSON. No markdown, no code fences, no explanation text.

ABSOLUTE RULES:
1. Every event MUST have a date AFTER {today.isoformat()} (future events only).
2. Only open-participation events — athletes can register and compete.
3. Return 15–20 events total.
4. NEVER include: Tour de France, Giro d'Italia, UCI World Tour, Olympics,
   Paralympic Games, FIFA World Cup, professional-league-only events.
5. Always include distances in the description field
   (e.g. "1.9 km swim / 90 km bike / 21.1 km run" for a 70.3).

JSON schema — output EXACTLY this structure:
{{
  "events": [
    {{
      "event_name": "string",
      "sport": "running|cycling|swimming|triathlon",
      "league": "string",
      "date": "YYYY-MM-DD",
      "location": "City, Country",
      "description": "Distances and key details about the event",
      "source_url": "https://... or empty string",
      "registration_url": "https://... or empty string",
      "event_category": "goal_event|stepping_stone|feeder_event"
    }}
  ]
}}

event_category definitions (use EXACTLY these strings):
  goal_event    → directly matches the athlete's stated goal ("{goal_event}")
  stepping_stone → shorter or easier race that builds toward the goal
                   (e.g. Olympic Triathlon before an Ironman goal)
  feeder_event  → individual-discipline race to strengthen a specific leg
                   (e.g. a half marathon to improve the run in a triathlon)
"""


def _build_user_prompt(
    primary_sports: List[str],
    gender: Optional[str],
    experience_level: Optional[str],
    goal_event: Optional[str],
    location: Optional[str],
    location_mode: Optional[str],
    time_horizon: Optional[str],
    goal_count: int,
    step_count: int,
    feeder_count: int,
) -> str:
    sports_str = ", ".join(primary_sports) if primary_sports else "endurance sports"
    goal = goal_event or "endurance event"
    exp = (experience_level or "intermediate").lower()
    loc = location or "global"
    mode = location_mode or "Global events"

    # Difficulty guidance per level
    level_guidance = {
        "beginner": (
            "Sprint triathlon, fun runs (5 km–10 km), short sportives (<80 km), "
            "short open-water swims (750 m–1.5 km), beginner-friendly events."
        ),
        "intermediate": (
            "Ironman 70.3, half marathon, Olympic triathlon, century rides (~160 km), "
            "open-water swims (1.5 km–3 km), regional/national level events."
        ),
        "advanced": (
            "Full Ironman, marathon, ultra-endurance races, major open-water swims (5 km+), "
            "world-series qualifiers, multi-day events."
        ),
    }
    diff_hint = level_guidance.get(exp, level_guidance["intermediate"])

    # Feeder mix guidance based on goal type
    feeder_mix = ""
    goal_lower = goal.lower()
    if any(g in goal_lower for g in ["ironman", "triathlon"]):
        feeder_mix = (
            f"  • {max(feeder_count // 3, 2)} running races "
            f"(e.g. half marathon, 10 km, marathon)\n"
            f"  • {max(feeder_count // 3, 2)} cycling events "
            f"(e.g. gran fondo, century ride, sportive)\n"
            f"  • {max(feeder_count // 3, 2)} swimming events "
            f"(e.g. open water 1.5 km, 3 km, 5 km)\n"
        )
    elif (
        any(g in goal_lower for g in ["marathon", "ultra"]) and "half" not in goal_lower
    ):
        feeder_mix = (
            f"  • {feeder_count // 2} shorter running races "
            f"(e.g. 5 km, 10 km, half marathon)\n"
            f"  • {feeder_count - feeder_count // 2} cross-training events "
            f"(cycling sportive or swim race for active recovery)\n"
        )
    elif "half marathon" in goal_lower:
        feeder_mix = (
            f"  • {max(feeder_count // 2, 3)} shorter running races "
            f"(e.g. 5 km, 10 km parkrun, 15 km)\n"
            f"  • {feeder_count - max(feeder_count // 2, 3)} cross-training events "
            f"(easy cycling ride or open water swim)\n"
        )
    elif any(g in goal_lower for g in ["5k", "10k", "5 km", "10 km"]):
        feeder_mix = (
            f"  • {feeder_count - 2} shorter running races "
            f"(e.g. parkrun 5 km, 5 km time trial, 8 km cross country)\n"
            f"  • 2 cross-training events "
            f"(cycling or swimming for active recovery and aerobic base)\n"
        )
    elif any(g in goal_lower for g in ["open water", "swim"]):
        feeder_mix = (
            f"  • {feeder_count - 3} open water or pool swimming events at "
            f"shorter distances (stepping up to the goal distance)\n"
            f"  • 2 running races (e.g. 5 km, 10 km — for aerobic base building)\n"
            f"  • 1 cycling event (e.g. short sportive — active recovery cross-training)\n"
        )
    elif any(g in goal_lower for g in ["gran fondo", "century", "cycling"]):
        feeder_mix = (
            f"  • {feeder_count - 2} cycling events at shorter distances "
            f"(e.g. 60 km sportive, 80 km ride, club race)\n"
            f"  • 2 running or swimming events "
            f"(e.g. 5 km run or open water swim — aerobic cross-training)\n"
        )
    else:
        feeder_mix = (
            f"  • Mix of {feeder_count} individual-discipline events across "
            f"running, cycling, and swimming\n"
        )

    # Sport-specific stepping-stone guidance
    stepping_stone_hint = ""
    if any(g in goal_lower for g in ["open water", "swim"]):
        stepping_stone_hint = (
            "Stepping stones should be shorter open-water swims "
            "or pool time-trial events that build toward the goal distance."
        )
    elif any(g in goal_lower for g in ["gran fondo", "century", "cycling"]):
        stepping_stone_hint = (
            "Stepping stones should be shorter cycling sportives or gravel rides "
            "building toward the goal distance."
        )
    elif any(g in goal_lower for g in ["5k", "10k"]):
        stepping_stone_hint = (
            "Stepping stones should be fun runs, parkruns, or club 5K/10K races "
            "at a slightly easier pace target."
        )

    location_hint = (
        f"Prioritise events in or very near '{loc}'. "
        if mode != "Global events"
        else "Include events worldwide. "
    )
    if mode == "Same continent":
        location_hint += (
            f"Then fill remaining slots with events on the same continent as '{loc}'. "
            f"Only fall back to global alternatives if insufficient regional events exist."
        )
    elif mode == "Preferred country only":
        location_hint += (
            f"Only include events in '{loc}' or directly bordering regions "
            f"if there are not enough in-country events."
        )

    return f"""Athlete profile:
  Primary sports   : {sports_str}
  Gender           : {gender or "any"}
  Experience level : {exp}
  Target goal      : {goal}
  Location         : {loc}
  Location mode    : {mode}
  Timeline         : {time_horizon or "any time"}

Generate EXACTLY:

1. {goal_count} × goal_event
   Events that directly match "{goal}".
   Examples:
     - Half Ironman goal → Ironman 70.3 races
     - Full Ironman goal → full Ironman races
     - Marathon goal     → marathon races
     {location_hint}

2. {step_count} × stepping_stone
   Shorter or easier races to build confidence toward the goal.
   Examples:
     - Ironman / 70.3 goal        → Olympic triathlon, Sprint triathlon
     - Marathon goal               → half marathon, 10 km race
     - Ultra endurance goal        → standard marathon, 50 km race
     - Open water swim goal        → shorter open water events (e.g. 1.5 km → 3 km → 5 km)
     - Gran Fondo / Century goal   → shorter sportives (60 km, 80 km)
     - 10K Run goal                → 5 km races, parkruns
     {stepping_stone_hint}

3. {feeder_count} × feeder_event
   Individual-discipline training races to strengthen specific legs.
{feeder_mix}

Experience level ({exp}) guidance for ALL events:
  {diff_hint}

IMPORTANT formatting rules:
  - date must be YYYY-MM-DD format, in the future
  - location must be "City, Country" format
  - For every triathlon / Ironman event, description MUST include full distances
    (swim_km / bike_km / run_km)
  - Prefer well-known, publicly accessible events with online registration
  - Spread dates across the timeline where possible (not all in the same month)
"""


# ---------------------------------------------------------------------------
# Main public function
# ---------------------------------------------------------------------------


def llm_event_lookup(
    primary_sports: List[str],
    gender: Optional[str] = None,
    location: Optional[str] = None,
    location_mode: str = "Global events",
    goal_event: Optional[str] = None,
    experience_level: Optional[str] = None,
    time_horizon: Optional[str] = None,
    llm=None,
) -> Optional[pd.DataFrame]:
    """
    Query the Groq / Llama LLM for upcoming endurance events.

    Returns a DataFrame with columns:
        event_name, sport, league, date, location, description,
        source_url, registration_url, event_category

    Returns None if the LLM is unavailable or returns unusable output.
    """
    if llm is None:
        print("DEBUG [llm_event_lookup]: LLM client is None — skipping")
        return None

    today = date.today()
    goal_count, step_count, feeder_count = _build_event_counts(
        goal_event or "", primary_sports or []
    )

    system_prompt = _build_system_prompt(today, goal_event or "endurance event")
    user_prompt = _build_user_prompt(
        primary_sports=primary_sports or [],
        gender=gender,
        experience_level=experience_level,
        goal_event=goal_event,
        location=location,
        location_mode=location_mode,
        time_horizon=time_horizon,
        goal_count=goal_count,
        step_count=step_count,
        feeder_count=feeder_count,
    )

    try:
        response = llm.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
            max_tokens=4096,
        )

        raw: str = response.choices[0].message.content
        print("DEBUG [llm_event_lookup]: raw output (first 600 chars):\n", raw[:600])

        data = _safe_parse_llm_json(raw)
        if data is None:
            print("DEBUG [llm_event_lookup]: JSON parsing returned None")
            return None

        # Accept {"events": [...]} or a bare list
        events: Optional[list] = None
        if isinstance(data, dict):
            events = data.get("events")
        elif isinstance(data, list):
            events = data

        if not events:
            print("DEBUG [llm_event_lookup]: no events in parsed JSON")
            return None

        df = pd.DataFrame(events)
        if df.empty:
            return None

        # ── Ensure event_category column exists and is valid ──────────────────
        if "event_category" not in df.columns:
            df["event_category"] = "feeder_event"
        else:
            # Sanitise: replace any unknown values with a sensible default
            def _sanitise_category(val: str) -> str:
                v = str(val).strip().lower()
                if v in VALID_CATEGORIES:
                    return v
                # Best-effort mapping from synonyms the LLM might use
                if any(kw in v for kw in ["goal", "target", "main"]):
                    return "goal_event"
                if any(kw in v for kw in ["step", "stone", "shorter", "warm"]):
                    return "stepping_stone"
                return "feeder_event"

            df["event_category"] = df["event_category"].apply(_sanitise_category)

        # ── Date parsing and future-only filter ───────────────────────────────
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df[df["date"].notna()]
        df = df[df["date"].dt.date > today]

        if df.empty:
            print(
                "DEBUG [llm_event_lookup]: all returned events are in the past — discarding"
            )
            return None

        # ── Ensure all expected columns exist ─────────────────────────────────
        for col in [
            "event_name",
            "sport",
            "league",
            "location",
            "description",
            "source_url",
            "registration_url",
        ]:
            if col not in df.columns:
                df[col] = ""

        print(
            f"DEBUG [llm_event_lookup]: {len(df)} future events "
            f"({df['event_category'].value_counts().to_dict()})"
        )
        return df.reset_index(drop=True)

    except Exception as exc:
        print(f"DEBUG [llm_event_lookup]: LLM call failed — {exc}")
        return None
