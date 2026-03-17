from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.evaluation.confidence_metrics import brier_score, calibration_table
from src.matching.learned_ranker import FEATURES, calibrated_confidence_pct, score_events_with_model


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

    df[FEATURES] = df[FEATURES].astype(float)
    for f in FEATURES:
        if df[f].isna().all():
            df[f] = 0.5
        else:
            med = float(df[f].median(skipna=True))
            df[f] = df[f].fillna(med)

    # Predict confidence (requires trained model + calibrator)
    model_scores = score_events_with_model(df)
    conf_pct = calibrated_confidence_pct(df, model_scores=model_scores)
    if conf_pct.isna().all():
        raise SystemExit("No calibrated confidence available (train model to generate calibrator).")

    # Define "good" = OK or Great
    y_true = (df["label"].astype(int) >= 1).astype(int).to_numpy()
    y_prob = (conf_pct.to_numpy(dtype=float) / 100.0).astype(float)

    print(f"Rows: {len(df)}")
    print(f"Brier score (lower is better): {brier_score(y_true, y_prob):.4f}")
    print("Calibration table (avg_pred vs frac_pos):")
    for row in calibration_table(y_true, y_prob, n_bins=10):
        print(row)


if __name__ == "__main__":
    main()

