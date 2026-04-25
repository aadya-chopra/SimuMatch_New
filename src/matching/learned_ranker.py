from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

try:
    import lightgbm as lgb  # type: ignore
except Exception:  # pragma: no cover
    lgb = None

import joblib


DEFAULT_MODEL_PATH = Path("models/real_event_ranker.txt")
DEFAULT_CALIBRATOR_PATH = Path("models/real_event_confidence_calibrator.joblib")

# Keep in sync with `scripts/train_real_event_ranker.py`
FEATURES: List[str] = [
    "similarity",
    "training_feasibility",
    "volume_score",
    "sport_match_score",
    "location_score",
    "difficulty_match_score",
    "reliability_score",
    "distance_fit_score",
    "goal_match_score",
    "experience_diff_match",
]


@lru_cache(maxsize=1)
def _load_booster(model_path: str) -> Optional["lgb.Booster"]:
    if lgb is None:
        return None
    path = Path(model_path)
    if not path.exists():
        return None
    try:
        return lgb.Booster(model_file=str(path))
    except Exception:
        return None


def score_events_with_model(
    events_df: pd.DataFrame,
    *,
    model_path: str | Path = DEFAULT_MODEL_PATH,
) -> pd.Series:
    """
    Returns a Series of model scores aligned to events_df.index.
    If the model isn't available, returns NaNs.
    """
    booster = _load_booster(str(model_path))
    if booster is None or events_df is None or events_df.empty:
        return pd.Series([np.nan] * (0 if events_df is None else len(events_df)), index=getattr(events_df, "index", None))

    X = events_df.copy()
    for f in FEATURES:
        if f not in X.columns:
            X[f] = np.nan
    X = X[FEATURES].astype(float)

    # If any required features missing, we can't score reliably
    if X.isna().any(axis=1).all():
        return pd.Series([np.nan] * len(events_df), index=events_df.index)

    try:
        preds = booster.predict(X)
        return pd.Series(preds, index=events_df.index, dtype="float64")
    except Exception:
        return pd.Series([np.nan] * len(events_df), index=events_df.index)


@lru_cache(maxsize=1)
def _load_calibrator(calibrator_path: str) -> Optional[object]:
    path = Path(calibrator_path)
    if not path.exists():
        return None
    try:
        payload = joblib.load(path)
        return payload.get("calibrator")
    except Exception:
        return None


def clear_model_cache() -> None:
    """Invalidate in-process model and calibrator caches so the next call reloads from disk."""
    _load_booster.cache_clear()
    _load_calibrator.cache_clear()


def calibrated_confidence_pct(
    events_df: pd.DataFrame,
    *,
    model_scores: Optional[pd.Series] = None,
    calibrator_path: str | Path = DEFAULT_CALIBRATOR_PATH,
) -> pd.Series:
    """
    Returns calibrated confidence in percent (0..100) aligned to events_df.index.
    Confidence definition: P(label>=1) based on isotonic regression over model scores.
    If no calibrator/model score is available, returns NaNs.
    """
    if events_df is None or events_df.empty:
        return pd.Series([], dtype="float64")

    calibrator = _load_calibrator(str(calibrator_path))
    if calibrator is None:
        return pd.Series([np.nan] * len(events_df), index=events_df.index)

    if model_scores is None:
        model_scores = score_events_with_model(events_df)

    if model_scores is None or model_scores.isna().all():
        return pd.Series([np.nan] * len(events_df), index=events_df.index)

    try:
        probs = calibrator.predict(model_scores.to_numpy(dtype=float))
        probs = np.clip(probs, 0.0, 1.0)
        return pd.Series((probs * 100.0).astype(float), index=events_df.index)
    except Exception:
        return pd.Series([np.nan] * len(events_df), index=events_df.index)
