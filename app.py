"""
AI Suicide Prevention Alert System — Backend (Final Round)
FastAPI server with VADER sentiment analysis, multi-zone geofencing,
behavioral risk scoring, normalized risk breakdown, and dynamic intervention plans.
"""

import math
from typing import Optional
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

app = FastAPI(title="AI Suicide Prevention Alert System")

# --- CORS ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# VADER Sentiment Analyzer (singleton)
# ---------------------------------------------------------------------------
vader = SentimentIntensityAnalyzer()

# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

class EvaluationRequest(BaseModel):
    user_id: str
    message: str
    lat: float
    lng: float
    time_of_day: str = "12:00"
    hours_isolated: int = 0

# ---------------------------------------------------------------------------
# Text risk: keyword matching + VADER sentiment (0-60 raw → normalized 0-100)
# ---------------------------------------------------------------------------

HIGH_RISK_KEYWORDS: list[str] = [
    "kill myself", "suicide", "want to die", "end my life",
    "no reason to live", "can't go on", "better off dead",
    "end it all",
]

MEDIUM_RISK_KEYWORDS: list[str] = [
    "hopeless", "goodbye", "alone", "worthless", "no hope",
    "end it", "give up", "can't take it", "don't want to be here",
    "nobody cares", "burden",
]

RAW_TEXT_MAX = 60


def calculate_text_risk(message: str) -> tuple[int, list[str], float]:
    """Return (raw_score 0-60, matched_keywords, sentiment_compound)."""
    msg_lower = message.lower()
    matched: list[str] = []
    score = 0

    for kw in HIGH_RISK_KEYWORDS:
        if kw in msg_lower:
            matched.append(kw)
            score += 15

    for kw in MEDIUM_RISK_KEYWORDS:
        if kw in msg_lower:
            matched.append(kw)
            score += 8

    # VADER sentiment scoring
    sentiment = vader.polarity_scores(message)
    compound = sentiment["compound"]

    if compound < -0.5:
        score += 25
    elif compound < -0.2:
        score += 15
    elif compound < 0:
        score += 5

    return min(score, RAW_TEXT_MAX), matched, round(compound, 4)


# ---------------------------------------------------------------------------
# Multi-point geofencing (0-40 raw → normalized 0-100)
# ---------------------------------------------------------------------------

HIGH_RISK_ZONES = [
    {"name": "Golden Gate Bridge",  "emoji": "🌉", "lat": 37.8199,  "lng": -122.4783},
    {"name": "Shinjuku Station",    "emoji": "🚂", "lat": 35.6896,  "lng": 139.7006},
    {"name": "Beachy Head Cliff",   "emoji": "🏔️", "lat": 50.7412,  "lng": 0.2053},
]

RAW_GEO_MAX = 40


def haversine(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Return distance in meters between two lat/lng points."""
    R = 6_371_000
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lng2 - lng1)
    a = (math.sin(d_phi / 2) ** 2
         + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2)
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def calculate_geo_risk(lat: float, lng: float) -> tuple[int, float, dict]:
    """Return (raw_score 0-40, distance_meters, closest_zone)."""
    closest_zone = None
    min_dist = float("inf")

    for zone in HIGH_RISK_ZONES:
        dist = haversine(lat, lng, zone["lat"], zone["lng"])
        if dist < min_dist:
            min_dist = dist
            closest_zone = zone

    dist = min_dist
    if dist <= 100:
        score = 40
    elif dist <= 500:
        score = 35
    elif dist <= 1000:
        score = 25
    elif dist <= 5000:
        score = 15
    else:
        score = 0

    return score, round(dist, 1), closest_zone


# ---------------------------------------------------------------------------
# Behavioral risk (0-15 raw → normalized 0-100)
# ---------------------------------------------------------------------------

RAW_BEHAVIOR_MAX = 15


def calculate_behavioral_risk(time_of_day: str, hours_isolated: int) -> tuple[int, bool]:
    """Return (raw_score 0-15, isolation_flag)."""
    try:
        hour = int(time_of_day.split(":")[0])
    except (ValueError, IndexError):
        hour = 12

    late_night = 0 <= hour <= 5
    long_isolation = hours_isolated >= 12

    if late_night and long_isolation:
        return 15, True
    elif late_night or long_isolation:
        return 5, long_isolation
    return 0, False


# ---------------------------------------------------------------------------
# Normalize raw scores → 0-100 risk_breakdown
# ---------------------------------------------------------------------------

def build_risk_breakdown(raw_text: int, raw_geo: int, raw_behavior: int) -> dict:
    """Normalize each raw component to 0-100 and return as a dictionary."""
    return {
        "text_risk": round(raw_text / RAW_TEXT_MAX * 100) if RAW_TEXT_MAX else 0,
        "geo_risk": round(raw_geo / RAW_GEO_MAX * 100) if RAW_GEO_MAX else 0,
        "behavior_risk": round(raw_behavior / RAW_BEHAVIOR_MAX * 100) if RAW_BEHAVIOR_MAX else 0,
    }


# ---------------------------------------------------------------------------
# Dynamic Intervention Plan
# ---------------------------------------------------------------------------

def generate_intervention_plan(
    risk_breakdown: dict,
    closest_zone_name: str,
    matched_keywords: list[str],
    isolation_flag: bool,
    hours_isolated: int = 0,
) -> list[str]:
    """Return 3 actionable instructions based on the dominant risk factor."""

    scores = [
        ("geo_risk", risk_breakdown["geo_risk"]),
        ("text_risk", risk_breakdown["text_risk"]),
        ("behavior_risk", risk_breakdown["behavior_risk"]),
    ]
    # Geo takes precedence on ties (most actionable)
    dominant = max(scores, key=lambda x: x[1])[0]

    # If everything is zero, return general guidance
    if all(s[1] == 0 for s in scores):
        return [
            "Continue standard monitoring — no elevated risk detected.",
            "Maintain periodic check-ins per protocol schedule.",
            "Document session as routine; no escalation required.",
        ]

    if dominant == "geo_risk":
        return [
            f"🚨 Dispatch transit authority / security team to {closest_zone_name} immediately.",
            f"📹 Activate CCTV surveillance around {closest_zone_name} perimeter.",
            f"📞 Coordinate with local emergency services for on-site response near {closest_zone_name}.",
        ]
    elif dominant == "text_risk":
        kw_str = ", ".join(matched_keywords[:3]) if matched_keywords else "crisis language"
        return [
            f"💬 Initiate de-escalation dialogue — user expressed: {kw_str}.",
            "🧠 Use reflective listening; avoid triggering language. Validate emotions first.",
            "📋 Offer concrete support: Crisis Line 988, local counseling resources, safety plan.",
        ]
    else:  # behavior_risk
        return [
            f"🏠 Welfare check required — user isolated for {hours_isolated}+ hours during late night.",
            "🌙 Coordinate with local outreach team for immediate late-night contact.",
            "⏰ Flag for priority follow-up within the next 2 hours.",
        ]


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------

@app.post("/api/evaluate")
async def evaluate(req: EvaluationRequest):
    # Raw component scores
    raw_text, matched_keywords, sentiment_score = calculate_text_risk(req.message)
    raw_geo, distance, closest_zone = calculate_geo_risk(req.lat, req.lng)
    raw_behavior, isolation_flag = calculate_behavioral_risk(
        req.time_of_day, req.hours_isolated
    )

    # Total (still based on raw scores, capped at 100)
    total = min(raw_text + raw_geo + raw_behavior, 100)
    alert = total >= 70

    # Normalized breakdown for radar chart
    risk_breakdown = build_risk_breakdown(raw_text, raw_geo, raw_behavior)

    # Dynamic intervention plan
    intervention_plan = generate_intervention_plan(
        risk_breakdown,
        closest_zone["name"],
        matched_keywords,
        isolation_flag,
        req.hours_isolated,
    )

    return {
        "user_id": req.user_id,
        "total_risk_score": total,
        "alert_triggered": alert,
        "closest_zone_name": closest_zone["name"],
        "closest_zone_emoji": closest_zone["emoji"],
        "closest_zone_lat": closest_zone["lat"],
        "closest_zone_lng": closest_zone["lng"],
        "distance_to_zone": distance,
        "sentiment_score": sentiment_score,
        "risk_breakdown": risk_breakdown,
        "intervention_plan": intervention_plan,
        "matched_keywords": matched_keywords,
        "isolation_flag": isolation_flag,
    }


# ---------------------------------------------------------------------------
# Serve frontend
# ---------------------------------------------------------------------------

app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def root():
    return FileResponse("static/index.html")
