import json
import re
import pandas as pd
from datetime import date


def _safe_parse_llm_json(text: str):
    try:
        text = re.sub(r"```json|```", "", text, flags=re.IGNORECASE).strip()
        # Prefer parsing the whole string first (best case: pure JSON)
        try:
            return json.loads(text)
        except Exception:
            pass

        # Fallback: extract the largest JSON object
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            return json.loads(match.group())

        # Fallback: extract the largest JSON array
        match = re.search(r"\[.*\]", text, re.DOTALL)
        if match:
            return json.loads(match.group())

        return None
    except Exception as e:
        print("DEBUG: JSON parsing failed:", e)
        return None


def llm_event_lookup(primary_sports, gender=None, location=None, location_mode="Global events", goal_event=None, experience_level=None, time_horizon=None, llm=None):
    if llm is None:
        print("DEBUG: LLM client is None")
        return None

    today = date.today()

    SYSTEM_PROMPT = f"""
You are an AI sports event discovery agent.

Return ONLY valid JSON.
NO markdown. NO explanations.

RULES:
- ONLY participation endurance events
- Sports: running, cycling, swimming, triathlon
- Events MUST be AFTER {today.isoformat()}
- Prefer FUTURE events (6–36 months ahead)

JSON SCHEMA:
{{
  "events": [
    {{
      "event_name": "",
      "sport": "",
      "league": "",
      "date": "YYYY-MM-DD",
      "location": "",
      "description": "",
      "source_url": "",
      "registration_url": ""
    }}
  ]
}}
"""

    user_prompt = f"""
Athlete profile:

Primary sports: {primary_sports}
Gender: {gender or "any"}
Experience level: {experience_level or "any"}
Target event type: {goal_event or "any endurance event"}

Preferred location: {location or "global"}
Location mode: {location_mode}

Participation timeline: {time_horizon or "any time"}

Find upcoming endurance participation events suitable for this athlete.

Rules:
- Only participation endurance events
- Athletes must be able to register
- DO NOT include professional races
- EXCLUDE:
  Tour de France
  UCI World Tour
  Giro d’Italia
  Olympics
- Prefer:
  Ironman
  Ironman 70.3
  Triathlon races
  Marathons
- Events must be future events
"""

    try:
        response = llm.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
        )

        raw = response.choices[0].message.content
        print("DEBUG LLM RAW OUTPUT:\n", raw)

        data = _safe_parse_llm_json(raw)
        if not data:
            return None

        # Accept either {"events":[...]} or a bare list of events
        events = None
        if isinstance(data, dict):
            events = data.get("events")
        elif isinstance(data, list):
            events = data

        if not events:
            return None

        df = pd.DataFrame(events)
        if df.empty:
            return None

        # ✅ CRITICAL FIX: convert date
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df[df["date"].notna()]
        df = df[df["date"].dt.date > today]

        print(f"DEBUG: LLM returned {len(df)} future events")
        return df.reset_index(drop=True)

    except Exception as e:
        print("DEBUG: LLM lookup failed:", e)
        return None
