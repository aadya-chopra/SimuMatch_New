import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

STREAMLIT_ROOT = Path(__file__).resolve().parents[1]
if str(STREAMLIT_ROOT) not in sys.path:
    sys.path.insert(0, str(STREAMLIT_ROOT))

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------
from utils.charts import plot_bar_chart, plot_radar_chart
from utils.load_data import load_or_synthesise_strava, load_profile

from src.matching.match_engine import (
    explain_sport_recommendation,
    normalize_cross_sport_similarity,
    recommend_cross_sport_from_strava,
)

# ---------------------------------------------------------------------------
# Page title
# ---------------------------------------------------------------------------
st.title("⚖️ Cross-Sport Compatibility")

# ---------------------------------------------------------------------------
# Guard — load data, stop early if unavailable
# ---------------------------------------------------------------------------
# Load profile first — required; strava is optional (we can synthesise)
try:
    profile = load_profile()
except Exception as e:
    st.warning(f"⚠️ Could not load athlete profile: {e}")
    st.stop()

if profile is None:
    st.warning(
        "⚠️ No athlete profile found. "
        "Please complete the **Athlete Profile** page first."
    )
    st.stop()

# Load Strava — falls back to synthetic when no CSV is present
try:
    strava, is_synthetic = load_or_synthesise_strava(profile)
except Exception as e:
    st.warning(f"⚠️ Could not load training data: {e}")
    st.stop()

if is_synthetic:
    st.info(
        "📊 **Estimated training data** — No Strava file was found. "
        "Compatibility scores are estimated from your profile (sport, experience, weekly hours). "
        "Upload your Strava CSV on the **Athlete Profile** page for real data.",
        icon="ℹ️",
    )

# ---------------------------------------------------------------------------
# Athlete header
# ---------------------------------------------------------------------------
st.markdown(
    f"### Athlete: {profile.get('name', 'Unknown')} "
    f"| Sport: {profile.get('primary_sport', '—')} "
    f"| Level: {profile.get('experience_level', '—')}"
)

st.divider()

# ---------------------------------------------------------------------------
# Compute compatibility (spinner + error guard)
# ---------------------------------------------------------------------------
norm = None
try:
    with st.spinner("Computing cross-sport compatibility..."):
        athlete_name = profile.get("name", "Unknown")

        raw = recommend_cross_sport_from_strava(
            strava,
            profile,
            display_name=athlete_name,
        )
        norm = normalize_cross_sport_similarity(raw)

        # Build human-readable explanations for each sport
        explanation_list = []
        for _, row in norm.iterrows():
            explanation_list.append(
                explain_sport_recommendation(
                    sport=row["sport"],
                    similarity=row["similarity"],
                    normalized_fit=row["normalized_fit"],
                    primary_sports=None,
                    strava_df=strava,
                )
            )
        norm["why_this_sport"] = explanation_list

except Exception as e:
    st.error(f"❌ Error computing cross-sport compatibility: {e}")
    st.stop()

if norm is None or norm.empty:
    st.warning(
        "No cross-sport compatibility data could be computed from the current profile."
    )
    st.stop()

# ---------------------------------------------------------------------------
# Section 1 — KPI metrics row
# ---------------------------------------------------------------------------
st.subheader("🏅 Compatibility Overview")

metric_cols = st.columns(len(norm))
for col, (_, row) in zip(metric_cols, norm.iterrows()):
    col.metric(
        label=row["sport"],
        value=f"{row['normalized_fit']:.0%}",
        delta=f"sim: {row['similarity']:.3f}",
    )

st.divider()

# ---------------------------------------------------------------------------
# Section 2 — Two charts side by side
# ---------------------------------------------------------------------------
st.subheader("📊 Compatibility Charts")

col_left, col_right = st.columns([1, 1])

with col_left:
    st.markdown("**Fit Score Ranking**")
    fig_bar = plot_bar_chart(norm)
    st.pyplot(fig_bar)
    plt.close(fig_bar)

with col_right:
    st.markdown("**Radar Overview**")
    categories = norm["sport"].tolist()
    values = norm["normalized_fit"].tolist()
    fig_radar = plot_radar_chart(
        categories=categories,
        values=values,
        title="Sport Compatibility Radar",
    )
    st.pyplot(fig_radar)
    plt.close(fig_radar)

st.divider()

# ---------------------------------------------------------------------------
# Section 3 — Sport compatibility cards (expandable)
# ---------------------------------------------------------------------------
st.subheader("🔍 Sport Compatibility Details")

for _, row in norm.iterrows():
    sport = row["sport"]
    fit = float(row["normalized_fit"])
    sim = float(row["similarity"])
    event = row.get("event", "—")
    why = row.get("why_this_sport", "—")

    with st.expander(f"{sport} — {fit:.0%} fit"):
        st.progress(fit)
        st.markdown(f"**Best matching event:** {event}")
        st.markdown(f"**Why:** {why}")
        st.markdown(f"**Similarity score:** {sim:.4f}")

st.divider()

# ---------------------------------------------------------------------------
# Section 4 — Raw data (collapsed)
# ---------------------------------------------------------------------------
with st.expander("🗃️ Raw Data", expanded=False):
    st.dataframe(norm, use_container_width=True)
