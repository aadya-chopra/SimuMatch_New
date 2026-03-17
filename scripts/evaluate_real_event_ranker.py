from __future__ import annotations

import json
from pathlib import Path

import sys
import os

import numpy as np
import pandas as pd

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.evaluation.ranking_metrics import evaluate_ranker
from src.matching.learned_ranker import FEATURES, score_events_with_model


LABELS_PATH = Path("data/labels/real_event_labels.csv")


def main():
    if not LABELS_PATH.exists():
        raise SystemExit(f"Missing labels file at {LABELS_PATH}.")

    df = pd.read_csv(LABELS_PATH)
    if df.empty:
        raise SystemExit("Labels file is empty.")

    feats = df["features_json"].apply(lambda s: json.loads(s) if isinstance(s, str) and s.strip() else {})
    for f in FEATURES:
        df[f] = feats.apply(lambda d: d.get(f, np.nan))

    # Same grouping as training
    df["query_id"] = (
        df["profile_name"].astype(str)
        + "|"
        + df["time_horizon"].astype(str)
        + "|"
        + df["labeled_at_utc"].astype(str).str.slice(0, 10)
    )

    # Fill missing features (backward compatible)
    df[FEATURES] = df[FEATURES].astype(float)
    for f in FEATURES:
        if df[f].isna().all():
            df[f] = 0.5
        else:
            med = float(df[f].median(skipna=True))
            df[f] = df[f].fillna(med)

    # Evaluate model vs baseline (compatibility_score from the logged features)
    baseline_score = feats.apply(lambda d: float(d.get("compatibility_score", 0.0)) if d.get("compatibility_score") is not None else 0.0)
    df["baseline_score"] = baseline_score.astype(float)

    df_for_model = df.copy()
    df_for_model = df_for_model.reset_index(drop=True)
    df_for_model["model_score"] = score_events_with_model(df_for_model)
    # If no model available, skip model evaluation
    has_model = df_for_model["model_score"].notna().any()

    rep_base = evaluate_ranker(df, query_col="query_id", label_col="label", score_col="baseline_score")
    print("Baseline (compatibility_score) ranking:")
    print(rep_base)

    if has_model:
        rep_model = evaluate_ranker(df_for_model, query_col="query_id", label_col="label", score_col="model_score")
        print("\nLearned model ranking:")
        print(rep_model)
    else:
        print("\nLearned model ranking: SKIPPED (no trained model found).")


if __name__ == "__main__":
    main()

