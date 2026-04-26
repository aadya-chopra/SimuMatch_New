# ─────────────────────────────────────────────────────────────────────────────
#  Athlete_Profile_Upload.py  |  SimuMatch – Athlete Onboarding & Profile View
# ─────────────────────────────────────────────────────────────────────────────

import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
SRC_PATH = os.path.join(ROOT, "src")
STREAMLIT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

for p in (SRC_PATH, ROOT, STREAMLIT_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

from utils.load_data import (
    get_strava_owner,
    load_profile,
    load_strava,
    save_strava_owner,
)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Athlete Profile – SimuMatch",
    page_icon="👤",
    layout="wide",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
/* Profile card */
.profile-card {
    background: linear-gradient(135deg, #1a2a4a 0%, #1e3460 100%);
    border: 1px solid #2a4a80;
    border-radius: 14px;
    padding: 28px 32px;
    margin-bottom: 16px;
}
.profile-card h2 {
    color: #c9d1ff;
    margin-bottom: 4px;
    font-size: 1.6rem;
}
.profile-card .subtitle {
    color: #7b8fff;
    font-size: 0.9rem;
    margin-bottom: 0;
}

/* Stat pill */
.stat-pill {
    display: inline-block;
    background: #252840;
    border: 1px solid #3d4166;
    border-radius: 20px;
    padding: 4px 14px;
    font-size: 0.82rem;
    color: #c9d1ff;
    margin: 3px 3px 3px 0;
}

/* Section header */
.section-header {
    font-size: 1.05rem;
    font-weight: 700;
    color: #7b8fff;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin-bottom: 8px;
    margin-top: 4px;
}

/* Metric cards */
div[data-testid="metric-container"] {
    background: linear-gradient(135deg, #1e2132 0%, #252840 100%);
    border: 1px solid #3d4166;
    border-radius: 10px;
    padding: 14px 18px;
}
</style>
""",
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────────────────────────────────────
#  PAGE TITLE
# ─────────────────────────────────────────────────────────────────────────────
st.title("👤 Athlete Profile")
st.caption(
    "Complete your profile to get personalised event recommendations. "
    "You can update it at any time — the latest entry is always used."
)

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
#  SECTION 1 — ONBOARDING FORM
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    '<p class="section-header">🖊️ Athlete Onboarding</p>', unsafe_allow_html=True
)

with st.form("athlete_profile_form", clear_on_submit=False):
    # ── Row 1 · Identity ──────────────────────────────────────────────────────
    col_name, col_age, col_gender = st.columns([2, 1, 1])
    with col_name:
        name = st.text_input("Athlete Name", placeholder="e.g. Shaurya")
    with col_age:
        age = st.number_input("Age", min_value=10, max_value=90, value=22, step=1)
    with col_gender:
        gender = st.selectbox("Gender", ["Female", "Male", "Other"])

    st.markdown("")

    # ── Row 2 · Sport & Experience ────────────────────────────────────────────
    col_sport, col_exp, col_years = st.columns(3)
    with col_sport:
        primary_sport = st.selectbox(
            "Primary Sport",
            ["Triathlon", "Running", "Cycling", "Swimming", "Duathlon", "Other"],
        )
    with col_exp:
        experience_level = st.selectbox(
            "Experience Level",
            ["Beginner", "Intermediate", "Advanced"],
            index=1,
        )
    with col_years:
        years_training = st.slider("Years of Training", 0, 25, 3)

    st.markdown("")

    # ── Row 3 · Training Volume ───────────────────────────────────────────────
    col_hrs, col_dist = st.columns(2)
    with col_hrs:
        weekly_training_hours = st.slider(
            "Weekly Training Hours", min_value=1, max_value=35, value=8
        )
    with col_dist:
        longest_recent_distance = st.number_input(
            "Longest Recent Endurance Session (km)",
            min_value=1,
            max_value=300,
            value=20,
        )

    st.markdown("")

    # ── Row 4 · Discipline Experience ────────────────────────────────────────
    st.markdown("**Discipline Experience (0 = none, 10 = expert)**")
    col_sw, col_cy, col_ru = st.columns(3)
    with col_sw:
        swim_experience = st.slider("🏊 Swimming", 0, 10, 4)
    with col_cy:
        cycling_experience = st.slider("🚴 Cycling", 0, 10, 5)
    with col_ru:
        running_experience = st.slider("🏃 Running", 0, 10, 6)

    st.markdown("")

    # ── Row 5 · Goals ─────────────────────────────────────────────────────────
    col_goal, col_gdist, col_timeline = st.columns(3)
    with col_goal:
        goal_event = st.selectbox(
            "🎯 Target Event Type",
            [
                # ── Triathlon ──────────────────────────────
                "Ironman (Full)",
                "Half Ironman (70.3)",
                "Olympic Triathlon",
                "Sprint Triathlon",
                # ── Running ───────────────────────────────
                "Marathon (42.2 km)",
                "Half Marathon (21.1 km)",
                "10K Run",
                "5K Run",
                "Ultra Endurance (50 km+)",
                # ── Swimming ──────────────────────────────
                "Open Water Swim – 1.5 km",
                "Open Water Swim – 3 km",
                "Open Water Swim – 5 km",
                "Open Water Swim – 10 km",
                # ── Cycling ───────────────────────────────
                "Gran Fondo / Century Ride",
                # ── Other ─────────────────────────────────
                "Other",
            ],
        )
    with col_gdist:
        goal_distance = st.selectbox(
            "📏 Target Race Distance",
            [
                # ── Triathlon ──────────────────────────────
                "Ironman (3.8 km swim / 180 km bike / 42.2 km run)",
                "Ironman 70.3 (1.9 km / 90 km / 21.1 km)",
                "Olympic Triathlon (1.5 km / 40 km / 10 km)",
                "Sprint Triathlon (0.75 km / 20 km / 5 km)",
                # ── Running ───────────────────────────────
                "Marathon (42.2 km)",
                "Half Marathon (21.1 km)",
                "10 km",
                "5 km",
                "Ultra (50 km+)",
                # ── Swimming ──────────────────────────────
                "Open Water 1.5 km",
                "Open Water 3 km",
                "Open Water 5 km",
                "Open Water 10 km",
                # ── Cycling ───────────────────────────────
                "Gran Fondo / Century Ride (100+ km)",
                # ── Other ─────────────────────────────────
                "Other",
            ],
        )
    with col_timeline:
        timeline = st.selectbox(
            "Goal Timeline",
            [
                "Within 3 months",
                "Within 6 months",
                "Within 1 year",
                "More than 1 year",
            ],
            index=2,
        )

    st.markdown("")

    # ── Row 6 · Location ──────────────────────────────────────────────────────
    col_loc_mode, col_loc = st.columns(2)
    with col_loc_mode:
        location_mode = st.selectbox(
            "Event Location Preference",
            ["Global events", "Same continent", "Preferred country only"],
        )
    with col_loc:
        preferred_location = st.text_input(
            "Preferred Country / City",
            placeholder="e.g. Japan, Tokyo, India",
        )

    st.markdown("")

    # ── Submit ────────────────────────────────────────────────────────────────
    submitted = st.form_submit_button(
        "💾 Save Athlete Profile", type="primary", use_container_width=True
    )


# ─────────────────────────────────────────────────────────────────────────────
#  SAVE HANDLER
# ─────────────────────────────────────────────────────────────────────────────
if submitted:
    if not name.strip():
        st.error("❌ Please enter the athlete's name before saving.")
    else:
        profile_df = pd.DataFrame(
            [
                {
                    "name": name.strip(),
                    "age": age,
                    "gender": gender,
                    "primary_sport": primary_sport,
                    "experience_level": experience_level,
                    "years_training": years_training,
                    "weekly_training_hours": weekly_training_hours,
                    "longest_distance": longest_recent_distance,
                    "goal_event": goal_event,
                    "goal_distance": goal_distance,
                    "timeline": timeline,
                    "location_mode": location_mode,
                    "location": preferred_location.strip(),
                    "swim_experience": swim_experience,
                    "cycling_experience": cycling_experience,
                    "running_experience": running_experience,
                }
            ]
        )

        os.makedirs("data/user_input", exist_ok=True)
        profile_df.to_csv("data/user_input/profiles_rows.csv", index=False)

        st.success(
            f"✅ Profile saved successfully for **{name.strip()}**! "
            "Head to **Real Event Recommendations** to find your next race."
        )
        st.balloons()

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
#  SECTION 1b — STRAVA DATA UPLOAD (optional)
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    '<p class="section-header">📂 Training Data (Strava CSV — optional)</p>',
    unsafe_allow_html=True,
)

_strava_path = "data/user_input/strava_activities_rows.csv"
_strava_exists = os.path.exists(_strava_path) and os.path.getsize(_strava_path) > 0

if _strava_exists:
    try:
        _n_acts = len(pd.read_csv(_strava_path))
        # Check if the Strava file belongs to the current profile
        _current_strava_owner = get_strava_owner()
        _current_profile_name = ""
        try:
            _cp = load_profile()
            if _cp is not None:
                _current_profile_name = str(_cp.get("name", "")).strip().lower()
        except Exception:
            pass

        if _current_strava_owner is None:
            st.warning(
                f"⚠️ **{_n_acts} activities** found in the Strava file, but "
                "they appear to be **pre-loaded sample data** not belonging to any saved profile. "
                "SimuMatch will generate training estimates from your profile instead. "
                "Upload your own Strava export below to use real data.",
                icon="⚠️",
            )
        elif _current_strava_owner.strip().lower() != _current_profile_name:
            st.warning(
                f"⚠️ The Strava file on disk was uploaded by **{_current_strava_owner}**, "
                f"not the current profile. SimuMatch will use profile-based estimates. "
                "Upload your own Strava export below.",
                icon="⚠️",
            )
        else:
            st.success(
                f"✅ Real Strava data on file — **{_n_acts} activities** loaded."
            )
    except Exception:
        st.success("✅ Strava data file found.")
else:
    st.info(
        "ℹ️ No Strava file found. SimuMatch will **estimate** your training from your "
        "profile inputs (sport, experience, weekly hours). Upload a real export below "
        "for more accurate dashboards and recommendations.",
        icon="ℹ️",
    )

with st.expander(
    "📥 Upload your Strava activities CSV",
    expanded=not _strava_exists,
):
    col_inst, col_tip = st.columns([3, 2])

    with col_inst:
        st.markdown(
            """
**How to export your Strava activities:**

1. Log in to [strava.com](https://www.strava.com)
2. Click your profile picture → **Settings**
3. Scroll to **My Account → Download or Delete Your Account**
4. Click **Request Your Archive** — Strava emails you a `.zip`
5. Unzip and find **`activities.csv`** inside
6. Upload it here ⬇️

Alternatively, export via a third-party tool like
[Sauce for Strava](https://www.sauce4strava.com/) or the Strava API.
"""
        )

    with col_tip:
        st.markdown(
            """
**What SimuMatch needs:**

| Column | Description |
|---|---|
| `type` | Run / Ride / Swim |
| `distance` | Metres |
| `moving_time` | Seconds |
| `start_date` | ISO timestamp |
| `average_speed` | m/s |

Extra columns are kept but optional.
"""
        )

    uploaded_file = st.file_uploader(
        "Choose your Strava activities CSV",
        type=["csv"],
        help="Upload your Strava activity export (activities.csv or similar)",
    )

    if uploaded_file is not None:
        try:
            df_upload = pd.read_csv(uploaded_file)

            # Normalise column names — Strava native exports use different casing
            df_upload.columns = [
                c.strip().lower().replace(" ", "_") for c in df_upload.columns
            ]

            # Map Strava's own native export column names → SimuMatch schema
            _native_map = {
                "activity_type": "type",
                "elapsed_time": "moving_time",
                "activity_date": "start_date",
            }
            for _old, _new in _native_map.items():
                if _old in df_upload.columns and _new not in df_upload.columns:
                    df_upload = df_upload.rename(columns={_old: _new})

            # Validate required columns
            _required = {"type", "distance", "moving_time"}
            _missing = _required - set(df_upload.columns)

            if _missing:
                st.error(
                    f"❌ Missing required columns: **{', '.join(sorted(_missing))}**. "
                    "Please check you uploaded a valid Strava activities export."
                )
            else:
                os.makedirs("data/user_input", exist_ok=True)
                df_upload.to_csv(_strava_path, index=False)

                # Record ownership so other pages only use this file for the right athlete
                try:
                    _current_profile = load_profile()
                    if _current_profile is not None:
                        save_strava_owner(str(_current_profile.get("name", "")).strip())
                except Exception:
                    pass

                _n = len(df_upload)
                _breakdown = df_upload["type"].value_counts().head(5)
                _bd_str = ", ".join(f"{v} {k}" for k, v in _breakdown.items())
                st.success(
                    f"✅ **{_n} activities** saved! "
                    f"Breakdown: {_bd_str}. "
                    "Reload any page to see your real training data."
                )
                st.rerun()

        except Exception as _exc:
            st.error(f"❌ Could not read the uploaded file: {_exc}")

    # Remove button — lets user revert to profile-based estimates
    if _strava_exists:
        st.markdown("")
        if st.button(
            "🗑️ Remove Strava data (revert to profile estimates)",
            type="secondary",
        ):
            try:
                os.remove(_strava_path)
                # Clear ownership metadata
                _owner_path = os.path.join(
                    os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")),
                    "data",
                    "user_input",
                    "strava_owner.json",
                )
                if os.path.exists(_owner_path):
                    os.remove(_owner_path)
                st.success(
                    "Strava data removed. SimuMatch will now use profile estimates."
                )
                st.rerun()
            except Exception as _exc:
                st.error(f"Could not remove file: {_exc}")

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
#  SECTION 2 — CURRENT PROFILE CARD
# ─────────────────────────────────────────────────────────────────────────────
st.markdown('<p class="section-header">👤 Current Profile</p>', unsafe_allow_html=True)

try:
    profile = load_profile()
except Exception:
    profile = None

if profile is None:
    st.info(
        "ℹ️ No profile saved yet. Fill out the form above and click **Save Athlete Profile**."
    )
else:
    p_name = profile.get("name", "Athlete")
    p_sport = profile.get("primary_sport", "—")
    p_exp = profile.get("experience_level", "—")
    p_goal = profile.get("goal_event", "—")
    p_loc = profile.get("location", "—") or "—"
    p_timeline = profile.get("timeline", "—")
    p_age = profile.get("age", "—")
    p_gender = profile.get("gender", "—")
    p_years = profile.get("years_training", "—")
    p_hrs = profile.get("weekly_training_hours", "—")
    p_longest = profile.get("longest_distance", "—")
    p_swim = profile.get("swim_experience", "—")
    p_cycle = profile.get("cycling_experience", "—")
    p_run = profile.get("running_experience", "—")

    # ── Profile card ──────────────────────────────────────────────────────────
    st.markdown(
        f"""
<div class="profile-card">
    <h2>🏅 {p_name}</h2>
    <p class="subtitle">{p_gender} · Age {p_age} · {p_loc}</p>
    <br/>
    <span class="stat-pill">🏊 {p_sport}</span>
    <span class="stat-pill">⭐ {p_exp}</span>
    <span class="stat-pill">🎯 {p_goal}</span>
    <span class="stat-pill">⏳ {p_timeline}</span>
    <span class="stat-pill">📍 {p_loc}</span>
    <span class="stat-pill">🎯 {profile.get("goal_distance", "—")}</span>
</div>
""",
        unsafe_allow_html=True,
    )

    # ── Metric grid ───────────────────────────────────────────────────────────
    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("🗓️ Years Training", f"{p_years} yr{'s' if str(p_years) != '1' else ''}")
    mc2.metric("⏱️ Weekly Hours", f"{p_hrs} h/wk")
    mc3.metric("📏 Longest Session", f"{p_longest} km")
    mc4.metric("🌍 Location Mode", str(profile.get("location_mode", "—")))

    # ── Goal distance display ─────────────────────────────────────────────────
    p_goal_dist = profile.get("goal_distance", "—") or "—"
    if p_goal_dist and p_goal_dist != "—":
        st.markdown(f"**📏 Target Race Distance:** {p_goal_dist}")

    # ── Discipline experience bars ────────────────────────────────────────────
    if any(
        profile.get(k) is not None
        for k in ("swim_experience", "cycling_experience", "running_experience")
    ):
        st.markdown("")
        st.markdown("**Discipline Experience**")
        de1, de2, de3 = st.columns(3)

        def _exp_bar(col, label: str, val):
            with col:
                try:
                    v = int(val)
                except (TypeError, ValueError):
                    v = 0
                st.markdown(f"**{label}** — {v}/10")
                st.progress(v / 10)

        _exp_bar(de1, "🏊 Swimming", p_swim)
        _exp_bar(de2, "🚴 Cycling", p_cycle)
        _exp_bar(de3, "🏃 Running", p_run)

    with st.expander("🗃️ Full profile JSON", expanded=False):
        st.json(profile.to_dict() if hasattr(profile, "to_dict") else dict(profile))

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
#  SECTION 3 — STRAVA QUICK STATS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    '<p class="section-header">📈 Strava Activity Summary</p>', unsafe_allow_html=True
)

try:
    strava = load_strava()
except Exception:
    strava = None

if strava is None or strava.empty:
    st.info("ℹ️ No Strava data found at `data/user_input/strava_activities_rows.csv`.")
else:
    # ── Quick KPIs ─────────────────────────────────────────────────────────────
    total_acts = len(strava)
    type_counts = strava["type"].value_counts()

    dist_km = strava["distance"].sum() / 1_000.0
    time_h = strava["moving_time"].sum() / 3_600.0

    sk1, sk2, sk3, sk4 = st.columns(4)
    sk1.metric("Total Activities", str(total_acts))
    sk2.metric("Total Distance", f"{dist_km:,.1f} km")
    sk3.metric("Total Time", f"{time_h:,.1f} h")

    most_common = type_counts.idxmax() if not type_counts.empty else "—"
    sk4.metric("Most Common Sport", most_common)

    # ── Activity type breakdown ────────────────────────────────────────────────
    st.markdown("**Activity Breakdown**")
    breakdown_df = type_counts.reset_index().rename(
        columns={"index": "Sport", "type": "Count"}
    )
    # Handle both pandas < 2.0 and >= 2.0 column naming
    if "type" in breakdown_df.columns and "count" in breakdown_df.columns:
        breakdown_df = breakdown_df.rename(columns={"type": "Sport", "count": "Count"})
    elif "type" in breakdown_df.columns:
        breakdown_df.columns = ["Sport", "Count"]

    st.dataframe(breakdown_df, use_container_width=True, hide_index=True)

    # ── Recent 5 activities ────────────────────────────────────────────────────
    with st.expander("📋 Recent Activities (last 5)", expanded=False):
        try:
            recent = strava.copy()
            recent["dist_km"] = (recent["distance"] / 1_000.0).round(2)
            recent["duration_h"] = (recent["moving_time"] / 3_600.0).round(2)
            cols_show = [
                c
                for c in [
                    "start_date",
                    "name",
                    "type",
                    "dist_km",
                    "duration_h",
                    "suffer_score",
                ]
                if c in recent.columns
            ]
            recent_sorted = recent.sort_values("start_date", ascending=False).head(5)
            st.dataframe(
                recent_sorted[cols_show], use_container_width=True, hide_index=True
            )
        except Exception:
            st.info("Could not load recent activities.")
