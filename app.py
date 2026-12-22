import streamlit as st
import plotly.graph_objects as go
from weather_service import geocode_city, fetch_air_quality
from ai_coach import load_custom_ai_model, find_ml_safe_window, generate_ml_action_plan

st.set_page_config(
    page_title="AeroShield | Custom ML Climate & Air Coach",
    page_icon="🛡️",
    layout="wide",
)


def risk_badge(risk_score: float) -> tuple[str, str]:
    if risk_score < 30:
        return "Low Risk", "#10b981"
    elif risk_score < 55:
        return "Moderate Risk", "#f59e0b"
    elif risk_score < 78:
        return "High Risk", "#f97316"
    return "Severe Smog Hazard", "#ef4444"


with st.sidebar:
    st.title("🛡️ AeroShield")
    st.caption("Self-Contained ML Hyperlocal Air Quality & Climate Coach")

    city_input = st.text_input("Target City", value="Kathmandu")
    user_profile = st.selectbox(
        "Health & Activity Profile",
        [
            "Asthma / Respiratory Sensitivity",
            "Outdoor Worker / Delivery Rider",
            "Runner / Cyclist",
            "General Citizen / Family",
        ],
    )

    st.divider()
    st.subheader("Live Demo Controls")
    simulate_spike = st.toggle(
        "🔥 Simulate Wildfire / Inversion Spike",
        value=False,
        help="Simulates a sudden temperature inversion and smoke plume to test ML adaptation.",
    )
    st.success("✅ Custom ML Model Active (Zero API Keys Required)")

# Load & run custom local ML model
ml_model = load_custom_ai_model()
location = geocode_city(city_input)
df_raw, source_status = fetch_air_quality(location["lat"], location["lon"], simulate_spike=simulate_spike)
df = ml_model.predict_hourly(df_raw, profile=user_profile)
best_window = find_ml_safe_window(df, window_hours=2)

current_row = df.iloc[0]
current_risk = float(current_row["ml_risk_score"])
peak_risk = float(df["ml_risk_score"].max())
current_aqi = float(current_row["us_aqi"])
current_pm25 = float(current_row["pm2_5"])
category, badge_color = risk_badge(current_risk)

# Header
col_title, col_status = st.columns([3, 1])
with col_title:
    st.title(f"Air Quality & ML Safe-Window Forecast: {location['name']}")
    st.caption(f"Coordinates: {location['lat']:.2f}°N, {location['lon']:.2f}°E  |  Telemetry: **{source_status}**")
with col_status:
    st.markdown(
        f"""
        <div style="background:{badge_color}; padding:12px; border-radius:8px; text-align:center; color:white; font-weight:bold; margin-top:10px;">
            {category} ({current_risk}/100)
        </div>
        """,
        unsafe_allow_html=True,
    )

# KPI Metrics
k1, k2, k3, k4 = st.columns(4)
k1.metric("ML Personal Risk Score", f"{current_risk}/100", delta=f"Peak today: {peak_risk}/100", delta_color="inverse")
k2.metric("Fine Particulate (PM2.5)", f"{current_pm25:.1f} µg/m³", delta=f"US AQI: {int(current_aqi)}", delta_color="off")
k3.metric("ML Safest 2-Hr Window", f"{best_window['start_time']} – {best_window['end_time']}", delta=f"Avg Risk: {best_window['avg_risk']}/100")
k4.metric("Surface Wind & Dispersion", f"{current_row['wind_speed']:.1f} km/h", delta=current_row["dispersion_label"], delta_color="off")

st.divider()

# Main Split: Interactive Chart + Custom ML Coach
left_col, right_col = st.columns([1.35, 1])

with left_col:
    st.subheader("24-Hour ML Risk Curve & Pollutant Timeline")
    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=df["hour_label"],
            y=df["pm2_5"],
            name="PM2.5 (µg/m³)",
            marker_color="#38bdf8",
            opacity=0.65,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["hour_label"],
            y=df["ml_risk_score"],
            name="ML Personal Risk (0-100)",
            mode="lines+markers",
            line=dict(color="#f43f5e", width=3),
        )
    )

    fig.add_vrect(
        x0=best_window["start_time"],
        x1=best_window["end_time"],
        fillcolor="#10b981",
        opacity=0.20,
        line_width=0,
        annotation_text="ML Safe Window",
        annotation_position="top left",
    )

    fig.update_layout(
        template="plotly_dark",
        height=400,
        margin=dict(l=20, r=20, t=30, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis_title="Local Time (Next 24 Hours)",
        yaxis_title="Risk Score / Concentration",
    )
    st.plotly_chart(fig, use_container_width=True)

with right_col:
    st.subheader("🧠 Custom ML Health & Climate Coach")
    advice_md, engine_label = generate_ml_action_plan(
        city=location["name"],
        profile=user_profile,
        df_pred=df,
        best_window=best_window,
    )
    st.info(advice_md)
    st.caption(f"⚡ {engine_label}")

# Raw Telemetry & Model Output Table
with st.expander("Inspect Hourly Telemetry & ML Model Predictions"):
    st.dataframe(
        df[["hour_label", "ml_risk_score", "dispersion_label", "model_confidence", "us_aqi", "pm2_5", "wind_speed", "humidity"]].rename(
            columns={
                "hour_label": "Time",
                "ml_risk_score": "ML Risk (0-100)",
                "dispersion_label": "Dispersion Regime",
                "model_confidence": "Confidence (%)",
                "us_aqi": "US AQI",
                "pm2_5": "PM2.5 (µg/m³)",
                "wind_speed": "Wind (km/h)",
                "humidity": "Humidity (%)",
            }
        ),
        use_container_width=True,
    )
    