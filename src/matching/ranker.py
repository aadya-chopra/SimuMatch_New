# src/matching/ranker.py

import numpy as np


def compute_volume_score(strava_df, sport):
    """
    How much training volume matches this sport?
    """
    if strava_df is None or strava_df.empty:
        return 0.3

    sport_map = {
        "Cycling": ["Ride"],
        "Athletics": ["Run"],
        "Running": ["Run"],
        "Swimming": ["Swim"],
        "Triathlon": ["Run", "Ride", "Swim"],
        "Weightlifting": ["WeightTraining"],
    }

    activities = sport_map.get(sport, [])
    if not activities:
        return 0.2

    counts = strava_df["type"].value_counts()
    total = counts.sum()
    match_count = sum(counts.get(a, 0) for a in activities)

    if total == 0:
        return 0.2

    return round(match_count / total, 3)


def compute_sport_match_score(primary_sports, sport):
    """
    Whether this sport matches athlete's main sports.
    """
    if not primary_sports:
        return 0.5

    sport_lower = str(sport).lower()
    primary_lower = [str(s).lower() for s in primary_sports]

    if sport_lower in primary_lower:
        return 1.0

    return 0.4


def compute_location_score(event_location, athlete_location=None):
    """
    Simple location feasibility score.
    """
    if not athlete_location or not event_location:
        return 0.5

    if athlete_location.lower() in str(event_location).lower():
        return 1.0

    return 0.6


def compute_final_score(similarity, volume_score, sport_match, location_score):
    """
    Legacy final compatibility score (kept for backward compatibility).
    """
    final = (
        0.5 * similarity + 0.2 * volume_score + 0.2 * sport_match + 0.1 * location_score
    )
    return round(float(final), 4)


def compute_goal_match_score(event_row, goal_event: str, primary_sport: str) -> float:
    """
    Score [0.0–1.0] how well an event serves the athlete's stated goal.

    Scoring bands:
      1.0  → direct goal event  (e.g. goal=Half Ironman  →  Ironman 70.3 race)
      0.8  → stepping stone     (e.g. goal=Ironman        →  Olympic / Sprint tri)
      0.65 → feeder event       (individual discipline that trains toward goal)
      0.40 → primary sport match but not goal-aligned
      0.25 → generic endurance event
      0.10 → poor / no alignment
    """
    event_name = str(event_row.get("event_name", "")).lower()
    sport = str(event_row.get("sport", "")).lower()
    event_category = str(event_row.get("event_category", "")).lower()
    goal = str(goal_event).lower().strip()
    primary = str(primary_sport).lower().strip()

    # ── If the LLM already categorised the event, trust it ──────────────────
    if event_category == "goal_event":
        return 1.0
    if event_category == "stepping_stone":
        return 0.8
    if event_category == "feeder_event":
        return 0.65

    # ── Direct keyword match against athlete's goal ──────────────────────────
    GOAL_KEYWORDS = {
        # Existing triathlon / running entries (keep as-is)
        "ironman": [" ironman", "full ironman", "im kona", "im hawaii"],
        "half ironman": ["70.3", "half ironman", "ironman 70.3"],
        "olympic triathlon": ["olympic triathlon", "olympic distance triathlon"],
        "sprint triathlon": ["sprint triathlon", "sprint distance triathlon"],
        "marathon": ["marathon"],
        "half marathon": ["half marathon", "21.1 km", "21.1km"],
        "ultra endurance": ["ultra", "100 km", "100km", "century ironman"],
        # New: pure running
        "10k run": ["10k", "10 km", "10km", "10,000m"],
        "5k run": ["5k", "5 km", "5km", "parkrun", "fun run"],
        # New: open water swimming
        "open water swim": ["open water", "open-water", "ow swim"],
        "open water swim – 1.5 km": [
            "1.5 km swim",
            "1500m swim",
            "1.5km swim",
            "olympic swim",
        ],
        "open water swim – 3 km": ["3 km swim", "3km swim", "3 km open"],
        "open water swim – 5 km": ["5 km swim", "5km swim", "5 km open"],
        "open water swim – 10 km": ["10 km swim", "10km swim", "marathon swim"],
        # New: cycling
        "gran fondo": ["gran fondo", "granfondo", "sportive", "century ride"],
        "century ride": ["century ride", "gran fondo", "100 mile", "160 km"],
        "gran fondo / century ride": [
            "gran fondo",
            "granfondo",
            "century ride",
            "sportive",
        ],
    }

    for goal_key, keywords in GOAL_KEYWORDS.items():
        if goal_key in goal:
            if any(kw in event_name for kw in keywords):
                return 1.0

    # ── Stepping stone: shorter tri event toward an Ironman / tri goal ───────
    if any(g in goal for g in ["ironman", "triathlon"]):
        if "triathlon" in sport:
            return 0.8
        if any(kw in event_name for kw in ["olympic", "sprint", "70.3"]):
            return 0.75

    # ── Feeder: individual discipline races useful for the goal ──────────────
    FEEDER_MAP = {
        # Existing entries (keep as-is)
        "ironman": ["running", "cycling", "swimming"],
        "half ironman": ["running", "cycling", "swimming"],
        "olympic triathlon": ["running", "cycling", "swimming"],
        "sprint triathlon": ["running", "cycling", "swimming"],
        "marathon": ["running"],
        "half marathon": ["running"],
        "ultra endurance": ["running", "cycling"],
        # New: pure running goals → running feeder events
        "10k run": ["running"],
        "5k run": ["running"],
        # New: swimming goals → swimming feeder events
        "open water swim": ["swimming"],
        "open water swim – 1.5 km": ["swimming"],
        "open water swim – 3 km": ["swimming"],
        "open water swim – 5 km": ["swimming"],
        "open water swim – 10 km": ["swimming"],
        # New: cycling goals → cycling feeder events
        "gran fondo": ["cycling"],
        "century ride": ["cycling"],
        "gran fondo / century ride": ["cycling"],
    }

    for goal_key, feeders in FEEDER_MAP.items():
        if goal_key in goal:
            if sport in feeders:
                return 0.65

    # ── Primary sport alignment (but not goal-aligned) ───────────────────────
    if primary and (primary in sport or sport in primary):
        return 0.40

    # ── Generic endurance event ───────────────────────────────────────────────
    if sport in ["running", "cycling", "swimming", "triathlon"]:
        return 0.25

    return 0.10


def compute_experience_difficulty_match(event_row, experience_level: str) -> float:
    """
    Score [0.0–1.0] how well the event's difficulty matches the athlete's level.
    Uses a soft quadratic penalty around a target difficulty per level so that
    events too easy *or* too hard both lose score.

    Experience targets (mapped from estimate_event_difficulty which returns 0–1):
      beginner:     target ≈ 0.25  (sprint tri, fun run, short sportive)
      intermediate: target ≈ 0.55  (Olympic tri, half marathon, Ironman 70.3)
      advanced:     target ≈ 0.85  (full Ironman, marathon, ultra)
    """
    # Lazy import to avoid circular dependency
    from src.matching.event_difficulty import estimate_event_difficulty

    try:
        difficulty = float(estimate_event_difficulty(event_row))
    except Exception:
        difficulty = 0.5  # neutral fallback

    level_targets = {
        "beginner": 0.25,
        "intermediate": 0.55,
        "advanced": 0.85,
    }
    target = level_targets.get(str(experience_level).lower(), 0.55)

    # Quadratic penalty: score=1.0 when diff=0, ≈0.1 when diff≈0.60
    diff = abs(difficulty - target)
    score = max(0.0, 1.0 - (diff / 0.60) ** 2)
    return round(float(score), 3)
