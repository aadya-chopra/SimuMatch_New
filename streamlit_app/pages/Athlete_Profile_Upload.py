import streamlit as st
import pandas as pd
from utils.load_data import load_strava, load_profile
import sys, os

# Path setup
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
SRC_PATH = os.path.join(ROOT, "src")

if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)

st.title("📤 Athlete Profile")

# ---------------------------------------------------
# SECTION 1 — Athlete Onboarding Form
# ---------------------------------------------------

st.subheader(" Athlete Onboarding")

with st.form("athlete_profile_form"):

    name = st.text_input("Athlete Name")

    age = st.number_input("Age", 16, 80, 30)

    gender = st.selectbox(
        "Gender",
        ["Male", "Female", "Other"]
    )

    primary_sport = st.selectbox(
        "Primary Sport",
        ["Triathlon", "Running", "Cycling", "Swimming"]
    )

    experience_level = st.selectbox(
        "Experience Level",
        ["Beginner", "Intermediate", "Advanced"]
    )

    years_training = st.slider(
        "Years of Endurance Training",
        0, 20, 2
    )
    
    weekly_training_hours = st.slider(
        "Weekly Training Hours",
        1, 30, 8
    )
    
    longest_recent_distance = st.number_input(
        "Longest recent endurance session (km)",
        1, 200, 30
    )
    
    goal_event = st.selectbox(
        "Target Event Type",
        [
            "Ironman",
            "Half Ironman",
            "Olympic Triathlon",
            "Marathon",
            "Ultra Endurance"
        ]
    )
    
    timeline = st.selectbox(
        "Goal Timeline",
        [
            "Within 3 months",
            "Within 6 months",
            "Within 1 year",
            "More than 1 year"
        ]
   )
    
    location_mode = st.selectbox(
        "Event Location Preference",
        [
            "Preferred country only",
            "Same continent",
            "Global events"
        ]
    )
    
    preferred_location = st.text_input(
    "Preferred country / city (example: India)"
    )

    goal_distance = st.selectbox(
        "Target race distance",
        [
            "Ironman",
            "Ironman 70.3",
            "Olympic Triathlon",
            "Sprint Triathlon"
            ]
    )
    
    swim_experience = st.slider("Swimming experience (0-10)",0,10,3)

    cycling_experience = st.slider("Cycling experience (0-10)",0,10,5)

    running_experience = st.slider("Running experience (0-10)",0,10,6)
    
    submitted = st.form_submit_button("Save Athlete Profile")
# ---------------------------------------------------
# SAVE PROFILE
# ---------------------------------------------------

if submitted:

    profile_df = pd.DataFrame([{
        "name": name,
        "age": age,
        "gender": gender,
        "primary_sport": primary_sport,
        "experience_level": experience_level,
        "years_training": years_training,
        "weekly_training_hours": weekly_training_hours,
        "longest_distance": longest_recent_distance,
        "goal_event": goal_event,
        "timeline": timeline,
        "location_mode": location_mode,
        "location": preferred_location
    }])
    

    os.makedirs("data/user_input", exist_ok=True)

    profile_df.to_csv("data/user_input/profiles_rows.csv", index=False)

    st.success("✅ Profile saved successfully!")

# ---------------------------------------------------
# SECTION 2 — Load existing profile + Strava
# ---------------------------------------------------

st.subheader("👤 Current Profile")

try:
    profile = load_profile()
    st.json(profile.to_dict())
except:
    st.warning("No profile found yet. Please create one above.")

st.subheader("📈 Strava Activity Summary")

try:
    strava = load_strava()
    st.write(strava.head())
except:
    st.warning("No Strava data found.")