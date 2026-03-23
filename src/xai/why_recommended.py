"""
why_recommended.py
------------------
Rule-based XAI explanation builder for SimuMatch event recommendations.

Generates a human-readable "Why recommended" string per event row using
the scored feature columns that are available in the recommendation DataFrame.

Key fix vs previous version:
  - agent_confidence_pct → agent_confidence  (column name was wrong; broke
    confidence reasoning entirely)

New reasoning signals added:
  - event_category  (goal_event / stepping_stone / feeder_event)
  - goal_match_score
  - distance_fit_score
  - experience_diff_match
"""

from __future__ import annotations

from typing import Any


def _safe_float(value: Any, default: float = 0.0) -> float:
    """Coerce a value to float, returning `default` on failure."""
    if value is None:
        return default
    try:
        f = float(value)
        import math

        if math.isnan(f):
            return default
        return f
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# Primary builder
# ---------------------------------------------------------------------------


def build_why_recommended_v2(row) -> str:
    """
    Build a pipe-separated explanation string from the scored feature columns
    present in `row` (accepts both dict and pd.Series).

    Signals used (in order of importance):
      1. event_category  → goal / stepping-stone / feeder framing
      2. goal_match_score → how directly the event serves the stated goal
      3. similarity      → embedding similarity to athlete profile
      4. training_feasibility → can they prepare in time?
      5. distance_fit_score  → is the distance appropriate?
      6. agent_confidence    → rule-based overall confidence (0–100)
      7. sport               → discipline alignment
      8. experience_diff_match → difficulty vs experience level
    """
    reasons: list[str] = []

    # ── Feature extraction ────────────────────────────────────────────────────
    event_category = str(row.get("event_category", "")).lower().strip()
    sport = str(row.get("sport", "")).lower().strip()

    sim = _safe_float(row.get("similarity"))
    feas = _safe_float(row.get("training_feasibility"))
    dist_fit = _safe_float(row.get("distance_fit_score"), default=-1.0)
    goal_score = _safe_float(row.get("goal_match_score"), default=-1.0)
    conf = _safe_float(row.get("agent_confidence"))  # FIX: was agent_confidence_pct
    exp_diff = _safe_float(row.get("experience_diff_match"), default=-1.0)

    # ── 1. Event category framing ─────────────────────────────────────────────
    if event_category == "goal_event":
        reasons.append("🎯 Direct match to your stated goal")
    elif event_category == "stepping_stone":
        reasons.append("🪜 Stepping stone — builds confidence toward your goal")
    elif event_category == "feeder_event":
        reasons.append("🏋️ Training race — sharpens a specific discipline leg")

    # ── 2. Goal alignment score ───────────────────────────────────────────────
    if goal_score >= 0:
        if goal_score >= 0.90:
            reasons.append("Excellent goal alignment")
        elif goal_score >= 0.70:
            reasons.append("Strong goal alignment")
        elif goal_score >= 0.55:
            reasons.append("Moderate goal alignment")
        # Below 0.55 is already explained by event_category above

    # ── 3. Embedding similarity ───────────────────────────────────────────────
    if sim > 0.70:
        reasons.append("Very high profile-to-event similarity")
    elif sim > 0.55:
        reasons.append("Good profile similarity")
    elif sim > 0.40:
        reasons.append("Moderate profile similarity")

    # ── 4. Training feasibility ───────────────────────────────────────────────
    if feas >= 0.80:
        reasons.append("Plenty of time to prepare")
    elif feas >= 0.60:
        reasons.append("Training timeline is realistic")
    elif feas >= 0.40:
        reasons.append("Tight but achievable preparation window")
    elif feas > 0.0:
        reasons.append("Very tight timeline — start training immediately")

    # ── 5. Distance fit ───────────────────────────────────────────────────────
    if dist_fit >= 0:
        if dist_fit >= 0.80:
            reasons.append("Event distance aligns well with your training")
        elif dist_fit >= 0.55:
            reasons.append("Distance is within reach of your training volume")
        elif dist_fit >= 0.30:
            reasons.append("Distance is a stretch — good growth challenge")
        else:
            reasons.append(
                "Distance significantly exceeds current training — aim for it long-term"
            )

    # ── 6. Agent confidence (rule-based, 0–100) ───────────────────────────────
    if conf >= 75:
        reasons.append("High overall recommendation confidence")
    elif conf >= 55:
        reasons.append("Moderate recommendation confidence")

    # ── 7. Sport / discipline alignment ──────────────────────────────────────
    sport_labels = {
        "triathlon": "Multi-sport profile suits triathlon",
        "running": "Running volume supports this event",
        "cycling": "Cycling training aligns with this event",
        "swimming": "Swim training background relevant",
    }
    if sport in sport_labels and event_category not in (
        "goal_event",
        "stepping_stone",
        "feeder_event",
    ):
        # Only add if category framing didn't already convey the sport context
        reasons.append(sport_labels[sport])

    # ── 8. Experience-difficulty match ────────────────────────────────────────
    if exp_diff >= 0:
        if exp_diff >= 0.80:
            reasons.append("Event difficulty matches your experience level well")
        elif exp_diff < 0.35:
            reasons.append(
                "Event difficulty may be above your current level — a challenge to grow into"
            )

    # ── Fallback ──────────────────────────────────────────────────────────────
    if not reasons:
        reasons.append("General endurance compatibility")

    return " | ".join(reasons)
