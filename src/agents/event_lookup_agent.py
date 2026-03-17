from src.agents.event_lookup_llm import llm_event_lookup
from src.agents.event_lookup_fallback import fallback_event_lookup
from src.agents.event_validation import normalize_validate_events_df


# ---------------------------------------------------
# Remove professional spectator races
# ---------------------------------------------------

def remove_pro_events(df):

    if df is None or df.empty:
        return df

    banned = [
        "tour de france",
        "tour of flanders",
        "giro",
        "vuelta",
        "uci world tour",
        "olympics",
        "world championship"
    ]

    mask = ~df["event_name"].str.lower().str.contains("|".join(banned), na=False)

    return df[mask]


# ---------------------------------------------------
# Filter by athlete goal event (Ironman etc.)
# ---------------------------------------------------

def filter_by_goal_event(df, goal_event):

    if df is None or df.empty or goal_event is None:
        return df

    return df[
        df["event_name"].str.contains(goal_event, case=False, na=False)
        |
        df["sport"].str.contains("triathlon", case=False, na=False)
    ]


# ---------------------------------------------------
# Filter by location preference
# ---------------------------------------------------

def filter_by_location(df, location, location_mode):

    if df is None or df.empty:
        return df

    if not location or location_mode == "Global events":
        return df

    if location_mode == "Preferred country only":
        return df[
            df["location"].str.contains(location, case=False, na=False)
        ]

    if location_mode == "Same continent":
        return df[
            df["location"].str.contains(location, case=False, na=False)
        ]

    return df


# ---------------------------------------------------
# Main Event Lookup Agent
# ---------------------------------------------------

def event_lookup_agent(
    profile_row,
    primary_sports,
    gender=None,
    location=None,
    location_mode=None,
    time_horizon="Any time",
    llm=None,
):

    print("DEBUG: event_lookup_agent called")

    location = profile_row.get("location")
    location_mode = profile_row.get("location_mode", "Global events")
    goal_event = profile_row.get("goal_event")

    # ---------------------------------------------
    # 1️⃣ Try LLM first
    # ---------------------------------------------

    llm_df = llm_event_lookup(
        primary_sports=primary_sports,
        gender=gender,
        location=location,
        time_horizon=time_horizon,
        llm=llm,
    )

    if llm_df is not None and not llm_df.empty:

        print("DEBUG: USING LLM EVENTS")

        llm_df = remove_pro_events(llm_df)

        llm_df = filter_by_goal_event(llm_df, goal_event)

        llm_df = filter_by_location(llm_df, location, location_mode)

        llm_df = normalize_validate_events_df(
            llm_df,
            time_horizon=time_horizon,
            grace_days=14,
        )
        return llm_df.reset_index(drop=True)

    # ---------------------------------------------
    # 2️⃣ Fallback if LLM fails
    # ---------------------------------------------

    print("DEBUG: FALLING BACK TO API / CSV")

    fallback_df = fallback_event_lookup(
        primary_sports=primary_sports,
        gender=gender,
    )

    fallback_df = filter_by_goal_event(fallback_df, goal_event)

    fallback_df = filter_by_location(
        fallback_df,
        location,
        location_mode
    )

    fallback_df = normalize_validate_events_df(
        fallback_df,
        time_horizon=time_horizon,
        grace_days=14,
    )
    return fallback_df.reset_index(drop=True)