from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import lightgbm as lgb  # type: ignore
except Exception:  # pragma: no cover
    lgb = None

import joblib
from sklearn.isotonic import IsotonicRegression


LABELS_PATH = Path("data/labels/real_event_labels.csv")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)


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

CALIBRATOR_PATH = MODEL_DIR / "real_event_confidence_calibrator.joblib"


def main():
    if not LABELS_PATH.exists():
        raise SystemExit(f"Missing labels file at {LABELS_PATH}. Label some events first.")

    df = pd.read_csv(LABELS_PATH)
    if df.empty:
        raise SystemExit("Labels file is empty. Label some events first.")

    # Parse features_json into columns (robust to missing keys)
    feats = df["features_json"].apply(lambda s: json.loads(s) if isinstance(s, str) and s.strip() else {})
    for f in FEATURES:
        df[f] = feats.apply(lambda d: d.get(f, np.nan))

    # Group by "query" = (profile_name, time_horizon, labeled_at batch day)
    # This is simple; you can improve grouping later (e.g., profile_id + run_id)
    df["query_id"] = (
        df["profile_name"].astype(str)
        + "|"
        + df["time_horizon"].astype(str)
        + "|"
        + df["labeled_at_utc"].astype(str).str.slice(0, 10)
    )

    # Drop rows missing labels
    df = df[df["label"].notna()].copy()
    df[FEATURES] = df[FEATURES].astype(float)
    # Backward compatibility: older labels may not have newer features.
    # Fill missing feature values with sensible defaults/medians instead of dropping all rows.
    for f in FEATURES:
        if df[f].isna().all():
            # neutral defaults for missing entire feature columns
            df[f] = 0.5
        else:
            med = float(df[f].median(skipna=True))
            df[f] = df[f].fillna(med)

    if df.empty:
        raise SystemExit("No usable labeled rows remained after label filtering.")

    # Build group sizes in query order
    q_counts = df.groupby("query_id").size()
    df = df.sort_values("query_id").reset_index(drop=True)
    group = q_counts.loc[df["query_id"].unique()].tolist()

    X = df[FEATURES]
    y = df["label"].astype(int)
    y_good = (y >= 1).astype(int)  # OK or Great => "good match"

    if lgb is not None:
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

        ranker.fit(X, y, group=group)

        out_path = MODEL_DIR / "real_event_ranker.txt"
        ranker.booster_.save_model(str(out_path))

        # ---- calibration: map model_score -> P(good match) ----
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

        print(f"Trained LightGBM ranker on {len(df)} labeled rows across {len(group)} query groups.")
        print(f"Saved model to {out_path}")
        print(f"Saved confidence calibrator to {CALIBRATOR_PATH}")
        print("Feature importances:")
        imp = pd.Series(ranker.booster_.feature_importance(), index=FEATURES).sort_values(ascending=False)
        print(imp.to_string())
        return

    # Fallback: pointwise model using scikit-learn
    from sklearn.ensemble import HistGradientBoostingRegressor

    model = HistGradientBoostingRegressor(random_state=42)
    model.fit(X, y)

    out_path = MODEL_DIR / "real_event_ranker_sklearn.joblib"
    joblib.dump(
        {
            "model": model,
            "features": FEATURES,
            "note": "Fallback model (pointwise regression). Install lightgbm for true LambdaRank.",
        },
        out_path,
    )

    # Calibrate fallback model too
    scores = model.predict(X)
    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(scores, y_good)
    joblib.dump(
        {
            "calibrator": calibrator,
            "label_definition": "P(label>=1) where label: 2=Great,1=OK,0=Bad",
        },
        CALIBRATOR_PATH,
    )

    print(f"Trained fallback sklearn model on {len(df)} labeled rows.")
    print(f"Saved model to {out_path}")
    print(f"Saved confidence calibrator to {CALIBRATOR_PATH}")


if __name__ == "__main__":
    main()

