"""
event_difficulty.py
-------------------
Estimates the difficulty of an endurance event as a score in [0, 1].

Strategy:
  1. Use already-parsed distance fields (swim_km, bike_km, run_km) when available.
  2. Fall back to keyword matching on event_name + description + league.
  3. Use sport-level defaults as a last resort.

Difficulty bands (approximate):
  0.90–0.95  Full Ironman, ultra-endurance (100 km+)
  0.75–0.85  Ironman 70.3, marathon, century ride (160 km)
  0.55–0.70  Olympic triathlon, half marathon, 80 km sportive
  0.35–0.50  Sprint triathlon, 10 km run, 40 km sportive, 1.5 km swim
  0.20–0.34  Fun run (5 km), beginner swim (<1 km), short sportive (<40 km)
"""

from __future__ import annotations


def estimate_event_difficulty(event_row) -> float:
    """
    Return a difficulty score in [0.0, 1.0] for a single event row
    (accepts both dict and pd.Series).
    """

    def _get(key: str, default="") -> str:
        v = event_row.get(key, default)
        return str(v) if v is not None else str(default)

    def _get_float(key: str, default: float = 0.0) -> float:
        try:
            v = event_row.get(key, default)
            if v is None:
                return default
            f = float(v)
            import math

            return default if math.isnan(f) else f
        except (TypeError, ValueError):
            return default

    sport = _get("sport").lower()
    league = _get("league").lower()
    event_name = _get("event_name").lower()
    description = _get("description").lower()
    text = f"{event_name} {description} {league}"

    # Distance data (parsed by event_validation.py)
    swim_km = _get_float("swim_km")
    bike_km = _get_float("bike_km")
    run_km = _get_float("run_km")

    # ── Ultra-endurance ───────────────────────────────────────────────────────
    if any(
        kw in text
        for kw in ["ultra", "100 km", "100km", "ironman hawaii", "im kona", "multi-day"]
    ):
        return 0.95

    # ── Full Ironman (3.8 / 180 / 42.2 km) ───────────────────────────────────
    if swim_km >= 3.5 and bike_km >= 150 and run_km >= 40:
        return 0.92
    if any(kw in text for kw in ["full ironman", " ironman "]) and "70.3" not in text:
        # Catch league name like "Ironman" without the distance substrings
        if "ironman" in league and "70.3" not in league:
            return 0.92
        if "ironman" in event_name and "70.3" not in event_name:
            return 0.92

    # ── Ironman 70.3 / Half Ironman (1.9 / 90 / 21.1 km) ────────────────────
    if swim_km >= 1.5 and bike_km >= 70 and run_km >= 15:
        return 0.78
    if any(kw in text for kw in ["70.3", "half ironman"]):
        return 0.78

    # ── Marathon (42.2 km run) ────────────────────────────────────────────────
    if run_km >= 40 and bike_km == 0 and swim_km == 0:
        return 0.80
    if "marathon" in text and "half" not in text and "70.3" not in text:
        return 0.80

    # ── Century ride / gran fondo ≥ 150 km ───────────────────────────────────
    if bike_km >= 150 and run_km == 0 and swim_km == 0:
        return 0.75
    if any(kw in text for kw in ["century ride", "gran fondo"]) and bike_km >= 100:
        return 0.72

    # ── Olympic triathlon (1.5 / 40 / 10 km) ─────────────────────────────────
    if swim_km >= 1.0 and bike_km >= 35 and run_km >= 8:
        return 0.60
    if "olympic triathlon" in text or ("olympic" in text and "triathlon" in sport):
        return 0.60

    # ── Half marathon (21.1 km) ───────────────────────────────────────────────
    if run_km >= 20 and run_km < 40 and bike_km == 0 and swim_km == 0:
        return 0.58
    if "half marathon" in text or "21.1" in text:
        return 0.58

    # ── Medium cycling (80–149 km) ────────────────────────────────────────────
    if bike_km >= 80 and run_km == 0 and swim_km == 0:
        return 0.55

    # ── Open water swim (≥ 3 km) ─────────────────────────────────────────────
    if swim_km >= 3.0 and bike_km == 0 and run_km == 0:
        return 0.55

    # ── Sprint triathlon (0.75 / 20 / 5 km) ──────────────────────────────────
    if swim_km > 0 and bike_km >= 15 and run_km >= 4:
        return 0.38
    if "sprint triathlon" in text:
        return 0.38

    # ── Generic triathlon (no distance parsed) ────────────────────────────────
    if "triathlon" in sport:
        return 0.55

    # ── 10 km run ────────────────────────────────────────────────────────────
    if run_km >= 8 and run_km < 20 and bike_km == 0 and swim_km == 0:
        return 0.40
    if "10 km" in text or "10km" in text or "10k run" in text:
        return 0.38

    # ── Shorter cycling (< 80 km) / sportive ─────────────────────────────────
    if bike_km >= 30 and run_km == 0 and swim_km == 0:
        return 0.42

    # ── 5 km run / fun run ───────────────────────────────────────────────────
    if run_km > 0 and run_km < 8:
        return 0.28
    if "5 km" in text or "5km" in text or "fun run" in text or "parkrun" in text:
        return 0.25

    # ── Open water swim (< 3 km) ─────────────────────────────────────────────
    if swim_km > 0 and bike_km == 0 and run_km == 0:
        return 0.38

    # ── Sport-level fallbacks ─────────────────────────────────────────────────
    if "running" in sport:
        return 0.40
    if "cycling" in sport:
        return 0.45
    if "swimming" in sport:
        return 0.38

    return 0.40
