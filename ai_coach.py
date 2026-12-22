import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor, GradientBoostingClassifier


class AeroShieldMLModel:
    """
    Custom, self-contained Machine Learning model for hyperlocal air quality:
    1. RandomForestRegressor: Predicts personal respiratory exposure risk (0-100)
       from PM2.5, Ozone, Wind Speed, Humidity, and Hour of Day.
    2. GradientBoostingClassifier: Classifies atmospheric dispersion state
       (0 = Clean Dispersion, 1 = Moderate Stagnation, 2 = Severe Smog Trap).
    """

    def __init__(self):
        self.risk_regressor = RandomForestRegressor(n_estimators=80, max_depth=6, random_state=42)
        self.dispersion_clf = GradientBoostingClassifier(n_estimators=60, max_depth=3, random_state=42)
        self.is_trained = False

    def train(self):
        """Train both ML models on synthetic atmospheric physics & EPA dose-response data."""
        rng = np.random.default_rng(42)
        n_samples = 1200

        pm25 = rng.uniform(5, 220, n_samples)
        ozone = rng.uniform(15, 150, n_samples)
        wind_speed = rng.uniform(0.5, 25.0, n_samples)
        humidity = rng.uniform(25, 98, n_samples)
        hour = rng.integers(0, 24, n_samples)

        # Feature matrix: [pm2_5, ozone, wind_speed, humidity, sin_hour, cos_hour]
        X = np.column_stack([
            pm25,
            ozone,
            wind_speed,
            humidity,
            np.sin(2 * np.pi * hour / 24),
            np.cos(2 * np.pi * hour / 24),
        ])

        # Target 1: Continuous Respiratory Risk Score (0 to 100)
        stagnation_factor = np.clip(12.0 / (wind_speed + 1.5), 0.5, 2.2)
        humidity_factor = 1.0 + np.maximum(0, (humidity - 70) * 0.006)
        raw_risk = (pm25 * 0.42 * humidity_factor + ozone * 0.18) * (0.75 + 0.25 * stagnation_factor)
        y_risk = np.clip(raw_risk + rng.normal(0, 2.5, n_samples), 0, 100)

        # Target 2: Atmospheric Dispersion Regime (0=Clear, 1=Trapped/Moderate, 2=Severe Inversion)
        y_regime = np.zeros(n_samples, dtype=int)
        y_regime[(pm25 > 45) | ((wind_speed < 6.0) & (pm25 > 30))] = 1
        y_regime[(pm25 > 110) | ((wind_speed < 3.5) & (pm25 > 75))] = 2

        self.risk_regressor.fit(X, y_risk)
        self.dispersion_clf.fit(X, y_regime)
        self.is_trained = True

    def _build_features(self, df: pd.DataFrame) -> np.ndarray:
        wind_speed = df["wind_speed"].values if "wind_speed" in df.columns else np.full(len(df), 5.0)
        humidity = df["humidity"].values if "humidity" in df.columns else np.full(len(df), 60.0)
        if "hour_num" in df.columns:
            hour_num = df["hour_num"].values
        elif "time" in df.columns:
            hour_num = pd.to_datetime(df["time"]).dt.hour.values
        else:
            hour_num = np.arange(len(df)) % 24

        return np.column_stack([
            df["pm2_5"].values,
            df["ozone"].values,
            wind_speed,
            humidity,
            np.sin(2 * np.pi * hour_num / 24),
            np.cos(2 * np.pi * hour_num / 24),
        ])

    def predict_hourly(self, df: pd.DataFrame, profile: str) -> pd.DataFrame:
        """Predict ML Risk Score and Dispersion Regime for every hour in the 24h dataframe."""
        if not self.is_trained:
            self.train()

        profile_multiplier = {
            "Asthma / Respiratory Sensitivity": 1.25,
            "Outdoor Worker / Delivery Rider": 1.18,
            "Runner / Cyclist": 1.22,
            "General Citizen / Family": 1.00,
        }.get(profile, 1.0)

        out = df.copy()
        if "wind_speed" not in out.columns:
            out["wind_speed"] = 5.0
        if "humidity" not in out.columns:
            out["humidity"] = 60.0

        X = self._build_features(out)
        base_risk = self.risk_regressor.predict(X)
        regimes = self.dispersion_clf.predict(X)
        regime_probs = self.dispersion_clf.predict_proba(X).max(axis=1)

        out["ml_risk_score"] = np.round(np.clip(base_risk * profile_multiplier, 0, 100), 1)
        out["dispersion_code"] = regimes
        out["model_confidence"] = np.round(regime_probs * 100, 1)

        regime_map = {0: "Active Dispersion", 1: "Boundary Stagnation", 2: "Severe Inversion Trap"}
        out["dispersion_label"] = out["dispersion_code"].map(regime_map)
        return out


@st.cache_resource
def load_custom_ai_model() -> AeroShieldMLModel:
    """Train and cache the custom Random Forest + Gradient Boosting model once."""
    model = AeroShieldMLModel()
    model.train()
    return model


def find_ml_safe_window(df_pred: pd.DataFrame, window_hours: int = 2) -> dict:
    """Use ML-predicted personal risk scores to locate the safest consecutive N-hour window."""
    best_risk = float("inf")
    best_start_idx = 0

    for i in range(len(df_pred) - window_hours + 1):
        slice_df = df_pred.iloc[i : i + window_hours]
        avg_risk = slice_df["ml_risk_score"].mean()
        if avg_risk < best_risk:
            best_risk = avg_risk
            best_start_idx = i

    window_slice = df_pred.iloc[best_start_idx : best_start_idx + window_hours]
    end_idx = min(best_start_idx + window_hours, len(df_pred) - 1)

    return {
        "start_time": df_pred.iloc[best_start_idx]["hour_label"],
        "end_time": df_pred.iloc[end_idx]["hour_label"],
        "avg_risk": round(float(best_risk), 1),
        "avg_aqi": round(float(window_slice["us_aqi"].mean()), 1),
        "avg_pm25": round(float(window_slice["pm2_5"].mean()), 1),
        "avg_wind": round(float(window_slice["wind_speed"].mean()), 1),
    }


def generate_ml_action_plan(city: str, profile: str, df_pred: pd.DataFrame, best_window: dict) -> tuple[str, str]:
    """Synthesize ML predictions into structured, personalized climate-health guidance."""
    now_row = df_pred.iloc[0]
    current_risk = float(now_row["ml_risk_score"])
    peak_risk = float(df_pred["ml_risk_score"].max())
    peak_hour = df_pred.loc[df_pred["ml_risk_score"].idxmax(), "hour_label"]
    regime = now_row["dispersion_label"]
    confidence = now_row["model_confidence"]

    if current_risk < 30:
        mask_protocol = "No respirator required. Ambient wind dispersion is keeping fine particulates low."
    elif current_risk < 55:
        mask_protocol = "Optional KN95 mask if commuting along congested corridors or during peak traffic."
    elif current_risk < 78:
        mask_protocol = "Wear a well-sealed KN95 / N95 mask outdoors; avoid sustained aerobic exertion."
    else:
        mask_protocol = "Mandatory N95 / FFP2 respirator outdoors. Relocate workouts indoors immediately."

    if best_window["avg_risk"] < 45:
        vent_strategy = (
            f"Open windows for cross-ventilation between **{best_window['start_time']} and {best_window['end_time']}** "
            f"(wind speeds reach {best_window['avg_wind']} km/h), then seal windows before {peak_hour}."
        )
    else:
        vent_strategy = (
            f"Keep exterior windows sealed all day due to **{regime}**. "
            f"Run indoor HEPA filtration on medium-high, especially around peak risk at **{peak_hour}**."
        )

    profile_advice = {
        "Asthma / Respiratory Sensitivity": (
            f"Your personal risk score is elevated by +25% sensitivity weighting (Current: **{current_risk}/100**). "
            f"Carry your rescue inhaler and restrict outdoor errands to **{best_window['start_time']}–{best_window['end_time']}**."
        ),
        "Outdoor Worker / Delivery Rider": (
            f"High cumulative inhalation exposure detected around **{peak_hour}** (Risk: **{peak_risk}/100**). "
            f"Use an N95 valve respirator during peak traffic and schedule breaks indoors outside {best_window['start_time']}–{best_window['end_time']}."
        ),
        "Runner / Cyclist": (
            f"High breathing rates multiply particulate deposition. Run strictly between "
            f"**{best_window['start_time']} and {best_window['end_time']}** (ML Risk Score: **{best_window['avg_risk']}/100**)."
        ),
        "General Citizen / Family": (
            f"Plan school pickups and family walks during **{best_window['start_time']}–{best_window['end_time']}** "
            f"when atmospheric mixing is strongest."
        ),
    }[profile]

    sms_text = (
        f"AeroShield ML ({city}): {regime} detected. Peak risk {int(peak_risk)}/100 at {peak_hour}. "
        f"Safest outdoor window: {best_window['start_time']}-{best_window['end_time']}."
    )

    plan_md = f"""
- **Atmospheric Regime:** **{regime}** ({confidence}% model confidence) — Current Personal Risk: **{current_risk}/100**.
- **Best Outdoor Window:** **{best_window['start_time']} – {best_window['end_time']}** (ML Risk: **{best_window['avg_risk']}/100**, Avg PM2.5: **{best_window['avg_pm25']} µg/m³**).
- **Mask & Gear Protocol:** {mask_protocol}
- **Home Ventilation Strategy:** {vent_strategy}
- **Profile Action ({profile}):** {profile_advice}
- **SMS Alert Preview:** *"{sms_text}"*
"""
    engine_tag = "Custom AeroShield ML Engine (RandomForestRegressor + GradientBoostingClassifier — 100% Local)"
    return plan_md.strip(), engine_tag