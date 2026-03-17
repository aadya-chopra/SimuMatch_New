import streamlit as st
from utils.load_data import load_profile, load_strava
from src.matching.match_engine import recommend_real_events_from_strava
import sys
import os
from pathlib import Path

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

for _, row in events.iterrows():

    st.markdown(f"### 🏁 {row['event_name']}")

    st.markdown(f"**Sport:** {row['sport']} | **League:** {row['league']}")
    st.markdown(f"**Date:** {row['date']} | **Location:** {row['location']}")

    st.markdown(f"**Readiness:** {row['readiness']}")

    confidence = row.get("agent_confidence_pct", None)
    
    if confidence is not None:
        st.markdown(f"🤖 Agent confidence: {confidence:.1f}%")
    else:
        st.markdown("🤖 Agent confidence: N/A")

    st.markdown(f"**Why recommended:** {row['why_recommended']}")

    if "description" in row:
        st.markdown(f"📝 *{row['description']}*")

    st.markdown(f"📈 Training feasibility score: {row['training_feasibility']:.2f}")

    st.markdown(f"📍 Location match: {profile['location']}")

    st.divider()