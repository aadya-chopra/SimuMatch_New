from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

try:
    import lightgbm as lgb  # type: ignore
except Exception:  # pragma: no cover
    lgb = None

from src.evaluation.confidence_metrics import brier_score, calibration_table
from src.evaluation.ranking_metrics import RankingReport, evaluate_ranker

LABELS_PATH = Path("data/labels/real_event_labels.csv")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "real_event_ranker.txt"
CALIBRATOR_PATH = MODEL_DIR / "real_event_confidence_calibrator.joblib"

# Keep in sync with learned_ranker FEATURES
FEATURES = [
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

# Minimum number of labeled rows required before the learned ranker overrides
# the heuristic compatibility_score. Below this threshold the model has too few
# examples to generalise and would produce noisy rankings.
MIN_TRAINING_ROWS = 10


@dataclass(frozen=True)
class ConfidenceReport:
    n_rows: int
    brier: float
    calibration_bins: list


def _load_labels(labels_path: Path = LABELS_PATH) -> Tuple[pd.DataFrame, pd.Series]:
    if not labels_path.exists():
        raise FileNotFoundError(f"Missing labels file at {labels_path}")
    df = pd.read_csv(labels_path)
    if df.empty:
        raise ValueError("Labels file is empty.")

    feats = df["features_json"].apply(
        lambda s: json.loads(s) if isinstance(s, str) and s.strip() else {}
    )
    for f in FEATURES:
        df[f] = feats.apply(lambda d: d.get(f, np.nan))

    # Group id (same as existing scripts)
    df["query_id"] = (
        df["profile_name"].astype(str)
        + "|"
        + df["time_horizon"].astype(str)
        + "|"
        + df["labeled_at_utc"].astype(str).str.slice(0, 10)
    )

    # Baseline score from logged compatibility_score
    df["baseline_score"] = feats.apply(
        lambda d: (
            float(d.get("compatibility_score", 0.0))
            if d.get("compatibility_score") is not None
            else 0.0
        )
    ).astype(float)

    # Fill missing feature values (backward compatible)
    df[FEATURES] = df[FEATURES].astype(float)
    for f in FEATURES:
        if df[f].isna().all():
            df[f] = 0.5
        else:
            med = float(df[f].median(skipna=True))
            df[f] = df[f].fillna(med)

    df = df[df["label"].notna()].copy()
    y = df["label"].astype(int)
    return df.reset_index(drop=True), y


def train_ranker_from_labels(labels_path: Path = LABELS_PATH) -> Dict:
    df, y = _load_labels(labels_path)
    if df.empty:
        raise ValueError("No labeled rows after filtering.")

    # Group sizes for LambdaRank
    q_counts = df.groupby("query_id").size()
    df = df.sort_values("query_id").reset_index(drop=True)
    group = q_counts.loc[df["query_id"].unique()].tolist()

    X = df[FEATURES]
    y_good = (df["label"].astype(int) >= 1).astype(int)  # OK or Great => good

    if lgb is None:
        raise RuntimeError(
            "LightGBM is not available. Install lightgbm to train the ranker."
        )

    ranker = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=10,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=42,
    )
    ranker.fit(X, df["label"].astype(int), group=group)
    ranker.booster_.save_model(str(MODEL_PATH))

    # Calibrator: model_score -> P(good)
    scores = ranker.booster_.predict(X)
    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(scores, y_good)
    joblib.dump(
        {
            "calibrator": calibrator,
            "label_definition": "P(label>=1) where label: 2=Great,1=OK,0=Bad",
        },
        CALIBRATOR_PATH,
    )

    # Invalidate the in-process LRU cache so the next call loads the new model
    try:
        from src.matching.learned_ranker import clear_model_cache

        clear_model_cache()
    except Exception:
        pass

    return {
        "trained_rows": int(len(df)),
        "trained_queries": int(df["query_id"].nunique()),
        "model_path": str(MODEL_PATH),
        "calibrator_path": str(CALIBRATOR_PATH),
        "min_rows_for_model": MIN_TRAINING_ROWS,
    }


def evaluate_from_labels(labels_path: Path = LABELS_PATH) -> Dict:
    from src.matching.learned_ranker import (
        calibrated_confidence_pct,
        score_events_with_model,
    )

    df, _ = _load_labels(labels_path)

    # Ranking metrics
    base_rep: RankingReport = evaluate_ranker(
        df, query_col="query_id", label_col="label", score_col="baseline_score"
    )

    df_model = df.copy()
    df_model["model_score"] = score_events_with_model(df_model)
    has_model = df_model["model_score"].notna().any()
    model_rep: Optional[RankingReport] = None
    if has_model:
        model_rep = evaluate_ranker(
            df_model, query_col="query_id", label_col="label", score_col="model_score"
        )

    # Confidence metrics
    conf_pct = calibrated_confidence_pct(df_model, model_scores=df_model["model_score"])
    conf_rep: Optional[ConfidenceReport] = None
    if conf_pct.notna().any():
        y_true = (df_model["label"].astype(int) >= 1).astype(int).to_numpy()
        y_prob = (conf_pct.to_numpy(dtype=float) / 100.0).astype(float)
        conf_rep = ConfidenceReport(
            n_rows=int(len(df_model)),
            brier=float(brier_score(y_true, y_prob)),
            calibration_bins=calibration_table(y_true, y_prob, n_bins=10),
        )

    return {
        "baseline_ranking": asdict(base_rep),
        "model_ranking": asdict(model_rep) if model_rep is not None else None,
        "confidence": asdict(conf_rep) if conf_rep is not None else None,
        "rows": int(len(df)),
        "queries": int(df["query_id"].nunique()),
    }
