import json as _json
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from utils.load_data import load_or_synthesise_strava, load_profile

from src.evaluation.confidence_metrics import brier_score, calibration_table
from src.evaluation.labeling import append_labels, label_to_int
from src.evaluation.ranking_metrics import evaluate_ranker
from src.evaluation.train_loop import evaluate_from_labels, train_ranker_from_labels
from src.matching.learned_ranker import FEATURES as _FEATURES
from src.matching.learned_ranker import (
    calibrated_confidence_pct,
    score_events_with_model,
)
from src.matching.match_engine import recommend_real_events_from_strava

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

strava, _strava_is_synthetic = load_or_synthesise_strava(profile)
if _strava_is_synthetic:
    st.info(
        "📊 **Estimated training data** — No Strava file was found. "
        "Event recommendations are based on your profile inputs. "
        "For more accurate results, upload your Strava CSV on the **Athlete Profile** page.",
        icon="ℹ️",
    )

# --------------------------------------------------
# UI
# --------------------------------------------------

st.title("🌍 Real Event Recommendations")

st.subheader("⏳ Participation Timeline")

col_sel, col_btn = st.columns([3, 1])
with col_sel:
    time_horizon = st.selectbox(
        "When do you want to participate?",
        [
            "Any time",
            "Within 3 months",
            "Within 6 months",
            "Within 1 year",
            "More than 1 year",
        ],
        index=2,
    )
with col_btn:
    # Vertical spacer so the button aligns with the selectbox
    st.write("")
    if st.button("🔄 Refresh recommendations"):
        st.session_state.pop("rec_events", None)
        st.session_state.pop("rec_cache_key", None)

# --------------------------------------------------
# Session-state caching for events
# --------------------------------------------------

cache_key = (
    f"{profile.get('name', '')}|"
    f"{profile.get('primary_sport', '')}|"
    f"{profile.get('goal_event', '')}|"
    f"{time_horizon}"
)

# If the profile or time_horizon genuinely changed (not a manual refresh),
# invalidate the cached events AND reset the label / notes maps so that
# widget keys built from the old event list don't collide with the new one.
prev_cache_key = st.session_state.get("rec_cache_key")
if prev_cache_key is not None and prev_cache_key != cache_key:
    st.session_state.pop("rec_events", None)
    st.session_state["label_map"] = {}
    st.session_state["notes_map"] = {}

# Fetch only when no valid cache exists (first run, manual refresh, or key change).
if "rec_events" not in st.session_state:
    with st.spinner(
        "🔍 Finding the best events for your profile… this may take 15–20 seconds"
    ):
        _fetched = recommend_real_events_from_strava(
            strava_df=strava,
            profile_row=profile,
            display_name=profile["name"],
            time_horizon=time_horizon,
        )
    st.session_state["rec_events"] = _fetched
    st.session_state["rec_cache_key"] = cache_key

# Single authoritative reference used everywhere below.
events = st.session_state["rec_events"]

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
# Initialize label / notes maps BEFORE the events loop
# (guards against the maps being absent on first run)
# --------------------------------------------------

if "label_map" not in st.session_state:
    st.session_state["label_map"] = {}
if "notes_map" not in st.session_state:
    st.session_state["notes_map"] = {}

# --------------------------------------------------
# Display results header
# --------------------------------------------------

st.subheader("🏁 Top Real-World Event Matches")

st.caption("Optional: label events (Great/OK/Bad) to improve ranking over time.")

# --------------------------------------------------
# Model diagnostics (labels-based)
# --------------------------------------------------
with st.expander("📊 Model diagnostics (from saved labels)", expanded=False):
    labels_path = PROJECT_ROOT / "data" / "labels" / "real_event_labels.csv"
    if labels_path.exists():
        lab = pd.read_csv(labels_path)
        st.write(
            f"Rows: {len(lab)} | Unique profiles: "
            f"{lab['profile_name'].nunique() if 'profile_name' in lab.columns else 'n/a'}"
        )
        cols_diag = st.columns([1, 1, 2])
        with cols_diag[0]:
            if st.button("Train model now", type="primary"):
                try:
                    info = train_ranker_from_labels(labels_path)
                    st.success(
                        f"Trained on {info['trained_rows']} rows. "
                        f"Saved: {info['model_path']}"
                    )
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

        if not lab.empty and {
            "label",
            "features_json",
            "profile_name",
            "time_horizon",
            "labeled_at_utc",
        }.issubset(lab.columns):
            # Baseline evaluation from logged compatibility_score
            feats = lab["features_json"].apply(
                lambda s: _json.loads(s) if isinstance(s, str) and s.strip() else {}
            )
            lab["baseline_score"] = feats.apply(
                lambda d: (
                    float(d.get("compatibility_score", 0.0))
                    if d.get("compatibility_score") is not None
                    else 0.0
                )
            )
            lab["query_id"] = (
                lab["profile_name"].astype(str)
                + "|"
                + lab["time_horizon"].astype(str)
                + "|"
                + lab["labeled_at_utc"].astype(str).str.slice(0, 10)
            )
            rep = evaluate_ranker(
                lab,
                query_col="query_id",
                label_col="label",
                score_col="baseline_score",
            )
            st.write(rep)

            # Confidence diagnostics (if model + calibrator exist)
            try:
                lab_feats = lab["features_json"].apply(
                    lambda s: _json.loads(s) if isinstance(s, str) and s.strip() else {}
                )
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
                    st.write(
                        f"Brier score (lower is better): "
                        f"**{brier_score(y_true, y_prob):.4f}**"
                    )
                    st.dataframe(
                        pd.DataFrame(calibration_table(y_true, y_prob, n_bins=10))
                    )
                else:
                    st.info(
                        "Confidence diagnostics unavailable "
                        "(train model to generate calibrator)."
                    )
            except Exception:
                st.info("Confidence diagnostics unavailable.")
        else:
            st.info("Labels file exists but is missing expected columns.")
    else:
        st.info("No labels saved yet. Label a few events and click 'Save labels'.")

# --------------------------------------------------
# Events display loop
# --------------------------------------------------

for _, row in events.iterrows():
    # ── Event category badge ───────────────────────────────────────────────
    cat = str(row.get("event_category", "")).lower().strip()
    if cat == "goal_event":
        st.success("🎯 **Goal Event** — directly matches your target")
    elif cat == "stepping_stone":
        st.info("🪜 **Stepping Stone** — shorter race to build toward your goal")
    elif cat == "feeder_event":
        st.warning(
            "🏋️ **Feeder / Training Race** — builds fitness in a specific discipline"
        )

    st.markdown(f"### 🏁 {row['event_name']}")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(f"**Sport:** {row['sport']}")
        st.markdown(f"**Date:** {row['date']}")
        readiness = row.get("readiness", "")
        if readiness:
            st.markdown(f"**Readiness:** {readiness}")
    with col_b:
        st.markdown(f"**League:** {row.get('league', '—')}")
        st.markdown(f"**Location:** {row['location']}")
        st.markdown(f"📍 Your location: {profile['location']}")

    # ── Distance info ──────────────────────────────────────────────────────
    dist_label = row.get("distance_label", "")
    if isinstance(dist_label, str) and dist_label.strip():
        swim_km = row.get("swim_km", 0) or 0
        bike_km = row.get("bike_km", 0) or 0
        run_km = row.get("run_km", 0) or 0
        dist_parts = []
        if float(swim_km) > 0:
            dist_parts.append(f"🏊 {swim_km} km swim")
        if float(bike_km) > 0:
            dist_parts.append(f"🚴 {bike_km} km bike")
        if float(run_km) > 0:
            dist_parts.append(f"🏃 {run_km} km run")
        dist_str = " / ".join(dist_parts) if dist_parts else dist_label
        st.markdown(f"📏 **Distance:** {dist_str}")

    # ── Why recommended ────────────────────────────────────────────────────
    why = row.get("why_recommended", "")
    if why:
        st.markdown(f"**Why recommended:** {why}")

    # ── Description ────────────────────────────────────────────────────────
    description = row.get("description", "")
    if isinstance(description, str) and description.strip():
        st.markdown(f"📝 *{description}*")

    # ── Score metrics row ──────────────────────────────────────────────────
    met1, met2, met3, met4 = st.columns(4)

    with met1:
        feas = row.get("training_feasibility", None)
        if feas is not None:
            st.metric("Training Feasibility", f"{float(feas):.0%}")

    with met2:
        dist_fit = row.get("distance_fit_score", None)
        if dist_fit is not None and str(dist_fit) != "nan":
            st.metric("Distance Fit", f"{float(dist_fit):.0%}")

    with met3:
        goal_sc = row.get("goal_match_score", None)
        if goal_sc is not None and str(goal_sc) != "nan":
            st.metric("Goal Match", f"{float(goal_sc):.0%}")

    with met4:
        confidence = row.get("agent_confidence", None)
        if confidence is not None:
            st.metric("Agent Confidence", f"{float(confidence):.0f}%")

    # ── Advanced scores (collapsed) ────────────────────────────────────────
    with st.expander("📊 Advanced scores", expanded=False):
        adv1, adv2, adv3 = st.columns(3)
        with adv1:
            reliability = row.get("reliability_score", None)
            if reliability is not None:
                st.caption(f"Data reliability: {float(reliability) * 100:.0f}%")
            model_score = row.get("model_score", None)
            if model_score is not None and str(model_score) != "nan":
                st.caption(f"Learned ranker score: {float(model_score):.4f}")
        with adv2:
            model_conf = row.get("model_confidence_pct", None)
            if model_conf is not None and str(model_conf) != "nan":
                st.caption(f"Calibrated confidence: {float(model_conf):.1f}%")
                if 40.0 <= float(model_conf) <= 60.0:
                    st.caption(
                        "⚠️ Model is uncertain here — labelling this event is valuable."
                    )
        with adv3:
            exp_diff = row.get("experience_diff_match", None)
            if exp_diff is not None and str(exp_diff) != "nan":
                st.caption(f"Experience–difficulty fit: {float(exp_diff):.0%}")

        model_expl = row.get("model_explanation", "")
        if isinstance(model_expl, str) and model_expl.strip():
            st.write("🔎 **Model explanation (SHAP):**", model_expl)

    # ── Registration link ──────────────────────────────────────────────────
    reg_url = row.get("registration_url", "")
    src_url = row.get("source_url", "")
    if isinstance(reg_url, str) and reg_url.startswith("http"):
        st.link_button("📝 Register", reg_url)
    elif isinstance(src_url, str) and src_url.startswith("http"):
        st.link_button("🔗 Event info", src_url)

    # ── Labeling UI ────────────────────────────────────────────────────────
    # Strip all components so the key always matches what append_labels builds
    # via the _event_key() helper in labeling.py.
    event_key = (
        f"{str(row.get('event_name', '')).strip()}|"
        f"{str(row.get('date', '')).strip()}|"
        f"{str(row.get('location', '')).strip()}"
    )
    cols = st.columns([1, 2])
    with cols[0]:
        label_text = st.selectbox(
            "Label",
            ["Unlabeled", "Great", "OK", "Bad"],
            key=f"label_{event_key}",
        )
        st.session_state["label_map"][event_key] = (
            label_to_int(label_text) if label_text != "Unlabeled" else None
        )
    with cols[1]:
        note = st.text_input(
            "Notes (optional)",
            value=st.session_state["notes_map"].get(event_key, ""),
            key=f"note_{event_key}",
            placeholder="e.g., too far, wrong distance, perfect timing",
        )
        st.session_state["notes_map"][event_key] = note

    st.divider()

# --------------------------------------------------
# Labeled-count badge
# --------------------------------------------------

labeled_count = sum(1 for v in st.session_state["label_map"].values() if v is not None)
if labeled_count > 0:
    st.caption(f"✅ {labeled_count} event(s) labeled and ready to save.")
else:
    st.caption("No events labeled yet — select Great / OK / Bad on any event above.")

# --------------------------------------------------
# Persist labels
# --------------------------------------------------

if st.button("Save labels", type="primary"):
    saved = append_labels(
        profile=profile,
        time_horizon=time_horizon,
        events_df=events,
        label_map={
            k: v for k, v in st.session_state["label_map"].items() if v is not None
        },
        notes_map=st.session_state["notes_map"],
    )
    if saved > 0:
        st.success(f"✅ Saved {saved} label(s) to data/labels/real_event_labels.csv")

        # Auto-retrain suggestion once enough labels have accumulated
        _labels_path = PROJECT_ROOT / "data" / "labels" / "real_event_labels.csv"
        if _labels_path.exists():
            try:
                _total = len(pd.read_csv(_labels_path))
                if _total >= 10:
                    st.info(
                        "💡 You now have enough labels to train the model. "
                        "Go to 'Model diagnostics' → 'Train model now'."
                    )
            except Exception:
                pass
    else:
        st.info("No labels selected yet.")
