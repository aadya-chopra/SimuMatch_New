import streamlit as st
from utils.load_data import load_profile, load_strava
from src.matching.match_engine import recommend_real_events_from_strava
from src.evaluation.labeling import append_labels, label_to_int
from src.evaluation.ranking_metrics import evaluate_ranker
from src.evaluation.confidence_metrics import brier_score, calibration_table
from src.matching.learned_ranker import FEATURES as _FEATURES, score_events_with_model, calibrated_confidence_pct
from src.evaluation.train_loop import train_ranker_from_labels, evaluate_from_labels
import sys
import os
from pathlib import Path
import pandas as pd
from pathlib import Path as _Path

# --------------------------------------------------
# Path setup
# --------------------------------------------------
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(ROOT_DIR)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# --------------------------------------------------
# Load profile
# --------------------------------------------------

profile = load_profile()

if profile is None:
    st.warning("Please complete athlete onboarding first.")
    st.stop()

strava = load_strava()

# --------------------------------------------------
# UI
# --------------------------------------------------

st.title("🌍 Real Event Recommendations")

st.subheader("⏳ Participation Timeline")

time_horizon = st.selectbox(
    "When do you want to participate?",
    [
        "Any time",
        "Within 3 months",
        "Within 6 months",
        "Within 1 year",
        "More than 1 year"
    ],
    index=2
)

# --------------------------------------------------
# Run recommendation engine
# --------------------------------------------------

events = recommend_real_events_from_strava(
    strava_df=strava,
    profile_row=profile,
    display_name=profile["name"],
    time_horizon=time_horizon
)

# --------------------------------------------------
# Safety checks
# --------------------------------------------------

if events is None or events.empty:
    st.warning("No events found for this configuration.")
    st.stop()

required_cols = ["event_name", "sport", "league", "date", "location"]

if not all(col in events.columns for col in required_cols):
    st.warning("No valid events returned.")
    st.dataframe(events)
    st.stop()

# --------------------------------------------------
# Display results
# --------------------------------------------------

st.subheader("🏁 Top Real-World Event Matches")

st.caption("Optional: label events (Great/OK/Bad) to improve ranking over time.")

# --------------------------------------------------
# Model diagnostics (labels-based)
# --------------------------------------------------
with st.expander("📊 Model diagnostics (from saved labels)", expanded=False):
    labels_path = _Path("data/labels/real_event_labels.csv")
    if labels_path.exists():
        lab = pd.read_csv(labels_path)
        st.write(f"Rows: {len(lab)} | Unique profiles: {lab['profile_name'].nunique() if 'profile_name' in lab.columns else 'n/a'}")
        cols_diag = st.columns([1, 1, 2])
        with cols_diag[0]:
            if st.button("Train model now", type="primary"):
                try:
                    info = train_ranker_from_labels(labels_path)
                    st.success(f"Trained on {info['trained_rows']} rows. Saved: {info['model_path']}")
                    st.rerun()
                except Exception as e:
                    st.error(f"Training failed: {e}")
        with cols_diag[1]:
            if st.button("Evaluate now"):
                try:
                    rep = evaluate_from_labels(labels_path)
                    st.session_state["last_eval"] = rep
                except Exception as e:
                    st.error(f"Evaluation failed: {e}")
        with cols_diag[2]:
            rep = st.session_state.get("last_eval")
            if rep:
                st.write("Latest evaluation:")
                st.json(rep)
        if not lab.empty and {"label", "features_json", "profile_name", "time_horizon", "labeled_at_utc"}.issubset(lab.columns):
            # Baseline evaluation from logged compatibility_score
            import json as _json
            feats = lab["features_json"].apply(lambda s: _json.loads(s) if isinstance(s, str) and s.strip() else {})
            lab["baseline_score"] = feats.apply(lambda d: float(d.get("compatibility_score", 0.0)) if d.get("compatibility_score") is not None else 0.0)
            lab["query_id"] = (
                lab["profile_name"].astype(str)
                + "|"
                + lab["time_horizon"].astype(str)
                + "|"
                + lab["labeled_at_utc"].astype(str).str.slice(0, 10)
            )
            rep = evaluate_ranker(lab, query_col="query_id", label_col="label", score_col="baseline_score")
            st.write(rep)

            # Confidence diagnostics (if model + calibrator exist)
            try:
                lab_feats = lab["features_json"].apply(lambda s: _json.loads(s) if isinstance(s, str) and s.strip() else {})
                for f in _FEATURES:
                    lab[f] = lab_feats.apply(lambda d: d.get(f, float("nan")))
                lab[_FEATURES] = lab[_FEATURES].astype(float)
                for f in _FEATURES:
                    if lab[f].isna().all():
                        lab[f] = 0.5
                    else:
                        med = float(lab[f].median(skipna=True))
                        lab[f] = lab[f].fillna(med)

                scores = score_events_with_model(lab)
                conf_pct = calibrated_confidence_pct(lab, model_scores=scores)
                if conf_pct.notna().any():
                    y_true = (lab["label"].astype(int) >= 1).astype(int).to_numpy()
                    y_prob = (conf_pct.to_numpy(dtype=float) / 100.0).astype(float)
                    st.write(f"Brier score (lower is better): **{brier_score(y_true, y_prob):.4f}**")
                    st.dataframe(pd.DataFrame(calibration_table(y_true, y_prob, n_bins=10)))
                else:
                    st.info("Confidence diagnostics unavailable (train model to generate calibrator).")
            except Exception:
                st.info("Confidence diagnostics unavailable.")
        else:
            st.info("Labels file exists but is missing expected columns.")
    else:
        st.info("No labels saved yet. Label a few events and click 'Save labels'.")

# Keep label widgets stable across reruns
if "label_map" not in st.session_state:
    st.session_state["label_map"] = {}
if "notes_map" not in st.session_state:
    st.session_state["notes_map"] = {}

for _, row in events.iterrows():

    st.markdown(f"### 🏁 {row['event_name']}")

    st.markdown(f"**Sport:** {row['sport']} | **League:** {row['league']}")
    st.markdown(f"**Date:** {row['date']} | **Location:** {row['location']}")

    st.markdown(f"**Readiness:** {row['readiness']}")

    confidence = row.get("agent_confidence", None)
    
    if confidence is not None:
        st.markdown(f"🤖 Agent confidence: {confidence:.1f}%")
    else:
        st.markdown("🤖 Agent confidence: N/A")

    reliability = row.get("reliability_score", None)
    if reliability is not None:
        st.markdown(f"✅ Event data reliability: {float(reliability) * 100:.0f}%")

    st.markdown(f"**Why recommended:** {row['why_recommended']}")

    if "description" in row:
        st.markdown(f"📝 *{row['description']}*")

    st.markdown(f"📈 Training feasibility score: {row['training_feasibility']:.2f}")

    st.markdown(f"📍 Location match: {profile['location']}")

    dist_label = row.get("distance_label", "")
    if isinstance(dist_label, str) and dist_label.strip():
        st.markdown(f"📏 Distance: {dist_label}")

    dist_fit = row.get("distance_fit_score", None)
    if dist_fit is not None and str(dist_fit) != "nan":
        st.caption(f"Distance fit: {float(dist_fit) * 100:.0f}%")

    model_score = row.get("model_score", None)
    if model_score is not None and str(model_score) != "nan":
        st.caption(f"Learned ranker score: {float(model_score):.4f}")

    model_conf = row.get("model_confidence_pct", None)
    if model_conf is not None and str(model_conf) != "nan":
        st.caption(f"Calibrated match confidence: {float(model_conf):.1f}%")
        if 40.0 <= float(model_conf) <= 60.0:
            st.caption("High value to label: model is uncertain (≈50%).")

    model_expl = row.get("model_explanation", "")
    if isinstance(model_expl, str) and model_expl.strip():
        with st.expander("🔎 Model explanation (why ranked high)", expanded=False):
            st.write(model_expl)

    # ---------------------------------------------
    # Labeling UI (Step 2)
    # ---------------------------------------------
    event_key = f"{row.get('event_name','')}|{row.get('date','')}|{row.get('location','')}"
    cols = st.columns([1, 2])
    with cols[0]:
        label_text = st.selectbox(
            "Label",
            ["Unlabeled", "Great", "OK", "Bad"],
            key=f"label_{event_key}",
        )
        st.session_state["label_map"][event_key] = label_to_int(label_text) if label_text != "Unlabeled" else None
    with cols[1]:
        note = st.text_input(
            "Notes (optional)",
            value=st.session_state["notes_map"].get(event_key, ""),
            key=f"note_{event_key}",
            placeholder="e.g., too far, wrong distance, perfect timing",
        )
        st.session_state["notes_map"][event_key] = note

    st.divider()

# ---------------------------------------------
# Persist labels
# ---------------------------------------------
if st.button("Save labels", type="primary"):
    saved = append_labels(
        profile=profile,
        time_horizon=time_horizon,
        events_df=events,
        label_map={k: v for k, v in st.session_state["label_map"].items() if v is not None},
        notes_map=st.session_state["notes_map"],
    )
    if saved > 0:
        st.success(f"Saved {saved} label(s) to data/labels/real_event_labels.csv")
    else:
        st.info("No labels selected yet.")