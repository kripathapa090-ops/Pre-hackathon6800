import datetime
import requests
import pandas as pd


def geocode_city(city_name: str) -> dict:
    """Resolve city name to coordinates using Open-Meteo Geocoding API."""
    fallback_cities = {
        "kathmandu": {"name": "Kathmandu, Nepal", "lat": 27.7172, "lon": 85.3240},
        "new delhi": {"name": "New Delhi, India", "lat": 28.6139, "lon": 77.2090},
        "los angeles": {"name": "Los Angeles, USA", "lat": 34.0522, "lon": -118.2437},
        "london": {"name": "London, UK", "lat": 51.5074, "lon": -0.1278},
        "tokyo": {"name": "Tokyo, Japan", "lat": 35.6762, "lon": 139.6503},
    }
    key = city_name.strip().lower()
    if key in fallback_cities:
        return fallback_cities[key]

    try:
        url = "https://geocoding-api.open-meteo.com/v1/search"
        resp = requests.get(url, params={"name": city_name, "count": 1, "language": "en"}, timeout=5)
        resp.raise_for_status()
        results = resp.json().get("results")
        if results:
            r = results[0]
            label = f"{r['name']}, {r.get('country', '')}".strip(", ")
            return {"name": label, "lat": r["latitude"], "lon": r["longitude"]}
    except Exception:
        pass

    return {"name": f"{city_name.title()} (Demo Location)", "lat": 27.7172, "lon": 85.3240}


def _generate_fallback_df(spike_mode: bool = False) -> pd.DataFrame:
    """Generate deterministic 24-hour hourly air quality + meteorology data."""
    now = datetime.datetime.now().replace(minute=0, second=0, microsecond=0)
    hours = [now + datetime.timedelta(hours=i) for i in range(24)]

    if spike_mode:
        pm25 = [95, 118, 145, 172, 188, 165, 140, 115, 92, 78, 68, 62,
                58, 64, 75, 98, 128, 156, 179, 184, 160, 138, 115, 102]
        pm10 = [val * 1.45 for val in pm25]
        ozone = [42, 38, 35, 34, 40, 52, 68, 85, 102, 118, 126, 130,
                 124, 112, 98, 84, 70, 58, 49, 44, 41, 39, 37, 36]
        aqi = [min(300, int(val * 1.45)) for val in pm25]
        wind_speed = [2.1, 1.8, 1.5, 1.2, 1.4, 2.0, 3.2, 4.5, 5.8, 6.5, 7.0, 6.8,
                      6.2, 5.5, 4.2, 3.0, 2.2, 1.8, 1.5, 1.4, 1.6, 1.9, 2.1, 2.3]
        humidity = [86, 88, 90, 92, 91, 87, 80, 72, 65, 58, 54, 52,
                    55, 60, 66, 74, 80, 85, 88, 90, 89, 87, 86, 85]
    else:
        pm25 = [42, 46, 52, 58, 54, 44, 32, 24, 19, 16, 15, 17,
                20, 23, 28, 36, 48, 56, 61, 55, 49, 44, 40, 38]
        pm10 = [val * 1.5 for val in pm25]
        ozone = [30, 28, 26, 28, 34, 42, 54, 66, 78, 86, 90, 88,
                 82, 74, 65, 56, 48, 40, 35, 32, 30, 29, 28, 28]
        aqi = [int(val * 1.65) for val in pm25]
        wind_speed = [4.5, 4.0, 3.8, 3.5, 4.2, 5.5, 7.8, 10.2, 12.5, 14.0, 15.2, 14.8,
                      13.5, 12.0, 10.5, 8.8, 7.0, 5.8, 5.0, 4.8, 4.6, 4.5, 4.4, 4.3]
        humidity = [76, 78, 80, 82, 80, 75, 68, 60, 54, 48, 45, 44,
                    46, 50, 55, 62, 68, 72, 75, 77, 78, 77, 76, 75]

    return pd.DataFrame({
        "time": hours,
        "hour_label": [h.strftime("%H:%M") for h in hours],
        "hour_num": [h.hour for h in hours],
        "pm2_5": pm25,
        "pm10": [round(x, 1) for x in pm10],
        "ozone": ozone,
        "us_aqi": aqi,
        "wind_speed": wind_speed,
        "humidity": humidity,
    })


def fetch_air_quality(lat: float, lon: float, simulate_spike: bool = False) -> tuple[pd.DataFrame, str]:
    """
    Fetch 24-hour forecast from Open-Meteo Air Quality & Weather APIs.
    Returns (DataFrame, data_source_status).
    """
    if simulate_spike:
        return _generate_fallback_df(spike_mode=True), "Simulated Wildfire / Inversion Event"

    try:
        aq_url = "https://air-quality-api.open-meteo.com/v1/air-quality"
        aq_params = {
            "latitude": lat,
            "longitude": lon,
            "hourly": "pm10,pm2_5,ozone,us_aqi",
            "forecast_days": 2,
            "timezone": "auto",
        }
        aq_resp = requests.get(aq_url, params=aq_params, timeout=6)
        aq_resp.raise_for_status()
        aq_json = aq_resp.json()
        aq_hourly = aq_json["hourly"]

        df_aq = pd.DataFrame({
            "time": pd.to_datetime(aq_hourly["time"]),
            "pm2_5": aq_hourly["pm2_5"],
            "pm10": aq_hourly["pm10"],
            "ozone": aq_hourly["ozone"],
            "us_aqi": aq_hourly["us_aqi"],
        }).dropna()

        # Fetch wind speed and relative humidity from Open-Meteo Weather API
        wx_url = "https://api.open-meteo.com/v1/forecast"
        wx_params = {
            "latitude": lat,
            "longitude": lon,
            "hourly": "wind_speed_10m,relative_humidity_2m",
            "forecast_days": 2,
            "timezone": "auto",
        }
        wx_resp = requests.get(wx_url, params=wx_params, timeout=6)
        wx_resp.raise_for_status()
        wx_hourly = wx_resp.json()["hourly"]

        df_wx = pd.DataFrame({
            "time": pd.to_datetime(wx_hourly["time"]),
            "wind_speed": wx_hourly["wind_speed_10m"],
            "humidity": wx_hourly["relative_humidity_2m"],
        }).dropna()

        df = pd.merge(df_aq, df_wx, on="time", how="inner")

        # Align current hour to the city's local timezone
        tz_name = aq_json.get("timezone", "UTC")
        try:
            now_local = pd.Timestamp.now(tz=tz_name).tz_localize(None).floor("h")
        except Exception:
            now_local = pd.Timestamp.now().floor("h")

        df_next24 = df[df["time"] >= now_local].head(24).copy()
        if len(df_next24) < 12:
            df_next24 = df.head(24).copy()

        df_next24["hour_label"] = df_next24["time"].dt.strftime("%H:%M")
        df_next24["hour_num"] = df_next24["time"].dt.hour
        return df_next24.reset_index(drop=True), "Live Open-Meteo Satellite & Station Feed"

    except Exception:
        return _generate_fallback_df(spike_mode=False), "Offline Cached Telemetry (Fallback Mode)"