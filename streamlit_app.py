import streamlit as st
import pandas as pd
import numpy as np
import requests
import altair as alt
from datetime import datetime, date, time, timedelta
from typing import Dict, Optional, Tuple
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor

st.set_page_config(
    page_title="Air Index + Weather Prediction",
    layout="wide",
    initial_sidebar_state="expanded",
)

CITY_COORDINATES: Dict[str, Tuple[Optional[float], Optional[float]]] = {
    "New York, USA": (40.7128, -74.0060),
    "Los Angeles, USA": (34.0522, -118.2437),
    "London, UK": (51.5074, -0.1278),
    "Paris, France": (48.8566, 2.3522),
    "Beijing, China": (39.9042, 116.4074),
    "Delhi, India": (28.6139, 77.2090),
    "Sydney, Australia": (-33.8688, 151.2093),
    "São Paulo, Brazil": (-23.5505, -46.6333),
    "Custom location": (None, None),
}

AQ_HOURLY = "us_aqi,pm2_5,pm10"
WEATHER_HOURLY = "temperature_2m,relative_humidity_2m,wind_speed_10m,surface_pressure,precipitation"
HISTORICAL_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"


def format_aqi_badge(aqi: float) -> Tuple[str, str]:
    if aqi <= 50:
        return "Good", "#00C853"
    if aqi <= 100:
        return "Moderate", "#FFD600"
    if aqi <= 150:
        return "Unhealthy for sensitive groups", "#FF6D00"
    if aqi <= 200:
        return "Unhealthy", "#D50000"
    if aqi <= 300:
        return "Very unhealthy", "#880E4F"
    return "Hazardous", "#4A148C"


def get_coordinate_inputs(city: str) -> Tuple[float, float]:
    if city != "Custom location":
        coords = CITY_COORDINATES[city]
        return coords[0], coords[1]
    latitude = st.sidebar.number_input("Latitude", value=37.7749, format="%.6f")
    longitude = st.sidebar.number_input("Longitude", value=-122.4194, format="%.6f")
    return latitude, longitude


def safe_api_get(url: str, params: dict) -> dict:
    try:
        response = requests.get(url, params=params, timeout=20)
        response.raise_for_status()
        payload = response.json()
        if isinstance(payload, dict) and payload.get("error"):
            raise ValueError(payload["error"])
        return payload
    except requests.exceptions.RequestException as exc:
        raise ConnectionError(f"Open-Meteo request failed: {exc}") from exc
    except ValueError as exc:
        raise ValueError(f"Open-Meteo returned invalid data: {exc}") from exc


@st.cache_data(ttl=600)
def fetch_open_meteo_air_quality(
    latitude: float,
    longitude: float,
    forecast_days: int = 2,
    past_days: int = 7,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": AQ_HOURLY,
        "forecast_days": forecast_days,
        "past_days": past_days,
        "timezone": "auto",
    }
    if start_date:
        params["start_date"] = start_date
    if end_date:
        params["end_date"] = end_date
    data = safe_api_get(AIR_QUALITY_URL, params)
    hourly = data.get("hourly", {})
    if not hourly or "time" not in hourly:
        raise ValueError("Air quality hourly data is missing from Open-Meteo response.")
    times = pd.to_datetime(hourly["time"])
    df = pd.DataFrame({
        "time": times,
        "us_aqi": hourly.get("us_aqi", [np.nan] * len(times)),
        "pm2_5": hourly.get("pm2_5", [np.nan] * len(times)),
        "pm10": hourly.get("pm10", [np.nan] * len(times)),
    })
    df = df.dropna(subset=["time"]).sort_values("time").reset_index(drop=True)
    return df


@st.cache_data(ttl=600)
def fetch_open_meteo_weather(
    latitude: float,
    longitude: float,
    models: str = "best_match",
    forecast_days: int = 2,
    past_days: int = 7,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": WEATHER_HOURLY,
        "models": models,
        "forecast_days": forecast_days,
        "past_days": past_days,
        "timezone": "auto",
    }
    if start_date:
        params["start_date"] = start_date
    if end_date:
        params["end_date"] = end_date
    data = safe_api_get(WEATHER_URL, params)
    hourly = data.get("hourly", {})
    if not hourly or "time" not in hourly:
        raise ValueError("Weather hourly data is missing from Open-Meteo response.")
    times = pd.to_datetime(hourly["time"])
    df = pd.DataFrame({
        "time": times,
        "temperature_2m": hourly.get("temperature_2m", [np.nan] * len(times)),
        "relative_humidity_2m": hourly.get("relative_humidity_2m", [np.nan] * len(times)),
        "wind_speed_10m": hourly.get("wind_speed_10m", [np.nan] * len(times)),
        "surface_pressure": hourly.get("surface_pressure", [np.nan] * len(times)),
        "precipitation": hourly.get("precipitation", [np.nan] * len(times)),
    })
    df = df.dropna(subset=["time"]).sort_values("time").reset_index(drop=True)
    return df


@st.cache_data(ttl=600)
def fetch_historical_forecast(
    latitude: float,
    longitude: float,
    hourly: str,
    start_date: str,
    end_date: str,
    models: str = "best_match",
) -> pd.DataFrame:
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": hourly,
        "start_date": start_date,
        "end_date": end_date,
        "models": models,
        "timezone": "auto",
    }
    data = safe_api_get(HISTORICAL_FORECAST_URL, params)
    hourly_data = data.get("hourly", {})
    if not hourly_data or "time" not in hourly_data:
        raise ValueError("Historical forecast hourly data is missing from Open-Meteo response.")
    times = pd.to_datetime(hourly_data["time"])
    df = {"time": times}
    for variable in hourly.split(","):
        df[variable] = hourly_data.get(variable, [np.nan] * len(times))
    result = pd.DataFrame(df).sort_values("time").reset_index(drop=True)
    return result


def merge_history_data(
    air_df: pd.DataFrame,
    weather_df: pd.DataFrame,
) -> pd.DataFrame:
    merged = pd.merge(air_df, weather_df, on="time", how="inner")
    merged = merged.sort_values("time").reset_index(drop=True)
    merged["hour"] = merged["time"].dt.hour
    merged["dayofweek"] = merged["time"].dt.dayofweek
    merged["lag_pm2_5_24"] = merged["pm2_5"].shift(24)
    merged["lag_us_aqi_24"] = merged["us_aqi"].shift(24)
    merged["lag_pm2_5_48"] = merged["pm2_5"].shift(48)
    merged["lag_us_aqi_48"] = merged["us_aqi"].shift(48)
    return merged


def build_training_data(df: pd.DataFrame, target_column: str) -> pd.DataFrame:
    training = df.copy()
    training["target"] = training[target_column].shift(-24)
    training = training.dropna(subset=["target", "lag_pm2_5_24", "lag_pm2_5_48", "lag_us_aqi_24", "lag_us_aqi_48", "temperature_2m", "relative_humidity_2m", "wind_speed_10m", "surface_pressure"])
    return training


def train_air_quality_models(df: pd.DataFrame) -> Tuple[RandomForestRegressor, RandomForestRegressor]:
    features = [
        "lag_pm2_5_24",
        "lag_pm2_5_48",
        "lag_us_aqi_24",
        "lag_us_aqi_48",
        "temperature_2m",
        "relative_humidity_2m",
        "wind_speed_10m",
        "surface_pressure",
        "hour",
        "dayofweek",
    ]
    train_us = build_training_data(df, "us_aqi")
    train_pm = build_training_data(df, "pm2_5")
    rf_us = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=1)
    rf_pm = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=1)
    if len(train_us) >= 40:
        rf_us.fit(train_us[features], train_us["target"])
    if len(train_pm) >= 40:
        rf_pm.fit(train_pm[features], train_pm["target"])
    return rf_us, rf_pm


def train_weather_models(df: pd.DataFrame) -> Tuple[HistGradientBoostingRegressor, HistGradientBoostingRegressor]:
    features = [
        "lag_pm2_5_24",
        "lag_pm2_5_48",
        "lag_us_aqi_24",
        "lag_us_aqi_48",
        "temperature_2m",
        "relative_humidity_2m",
        "wind_speed_10m",
        "surface_pressure",
        "hour",
        "dayofweek",
    ]
    train_temp = build_training_data(df, "temperature_2m")
    train_wind = build_training_data(df, "wind_speed_10m")
    hgb_temp = HistGradientBoostingRegressor(random_state=42)
    hgb_wind = HistGradientBoostingRegressor(random_state=42)
    if len(train_temp) >= 40:
        hgb_temp.fit(train_temp[features], train_temp["target"])
    if len(train_wind) >= 40:
        hgb_wind.fit(train_wind[features], train_wind["target"])
    return hgb_temp, hgb_wind


def make_prediction_point(
    model,
    feature_row: pd.Series,
) -> Optional[float]:
    if feature_row is None or model is None:
        return None
    features = [
        "lag_pm2_5_24",
        "lag_pm2_5_48",
        "lag_us_aqi_24",
        "lag_us_aqi_48",
        "temperature_2m",
        "relative_humidity_2m",
        "wind_speed_10m",
        "surface_pressure",
        "hour",
        "dayofweek",
    ]
    if any(pd.isna(feature_row[features])):
        return None
    return float(model.predict(feature_row[features].values.reshape(1, -1))[0])


def is_valid_number(value: Optional[float]) -> bool:
    return value is not None and not (isinstance(value, float) and np.isnan(value))


def compute_errors(actual: float, predicted: float) -> Tuple[Optional[float], Optional[float]]:
    if actual is None or predicted is None or not is_valid_number(actual) or not is_valid_number(predicted):
        return None, None
    mae = abs(actual - predicted)
    rmse = np.sqrt((actual - predicted) ** 2)
    return mae, rmse


def build_altair_line_chart(df: pd.DataFrame, title: str, y_label: str) -> alt.Chart:
    chart = (
        alt.Chart(df)
        .mark_line(point=True)
        .encode(
            x=alt.X("time:T", title="Time"),
            y=alt.Y("value:Q", title=y_label),
            color=alt.Color("source:N", title=None),
            tooltip=["time:T", "source:N", alt.Tooltip("value:Q", format=".2f")],
        )
        .properties(width="100%", height=320, title=title)
        .interactive()
    )
    return chart


def show_about_section() -> None:
    st.sidebar.header("About this platform")
    st.sidebar.write(
        "This app combines Open-Meteo forecasts with lightweight machine learning to build a 24-hour prediction layer for air quality and weather."
    )
    st.sidebar.markdown(
        "**Research-based model choices:**"
        "\n- Random Forest for air quality / PM2.5, backed by urban air pollution literature and strong feature handling."
        "\n- HistGradientBoosting for temperature and wind, a fast tree-based regressor suitable for operational forecasting."
        "\n- Open-Meteo `best_match` or `ecmwf_ifs` act as the baseline operational forecast."
        "\n- RF–LSTM hybrids are noted in the literature as strong PM2.5 predictors; full RF–LSTM is a planned v2 if GPU/training time allows."
    )


def render_live_mode(latitude: float, longitude: float, model_choice: str) -> None:
    st.header("Live forecast")
    now = datetime.utcnow()
    with st.spinner("Loading recent data from Open-Meteo..."):
        air_df = fetch_open_meteo_air_quality(latitude, longitude, forecast_days=2, past_days=7)
        weather_df = fetch_open_meteo_weather(latitude, longitude, model_choice, forecast_days=2, past_days=7)

    st.subheader("Latest conditions")
    latest_aq = air_df.loc[air_df["time"] <= air_df["time"].max()].iloc[-1]
    latest_weather = weather_df.loc[weather_df["time"] <= weather_df["time"].max()].iloc[-1]
    category, color = format_aqi_badge(latest_aq["us_aqi"])
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("US AQI", f"{latest_aq['us_aqi']:.0f}", delta=None)
    col2.metric("PM2.5", f"{latest_aq['pm2_5']:.1f} µg/m³")
    col3.metric("Temperature", f"{latest_weather['temperature_2m']:.1f} °C")
    col4.metric("Wind speed", f"{latest_weather['wind_speed_10m']:.1f} m/s")
    st.markdown(f"<div style='display:inline-block;padding:0.75rem 1rem;border-radius:0.75rem;background:{color};color:#ffffff;font-weight:700;'>Air quality category: {category}</div>", unsafe_allow_html=True)

    merge_df = merge_history_data(air_df, weather_df)
    cutoff = merge_df["time"].max() - timedelta(hours=48)
    history_df = merge_df[merge_df["time"] <= cutoff].copy()
    rf_aqi, rf_pm = train_air_quality_models(history_df)
    hgb_temp, hgb_wind = train_weather_models(history_df)
    cutoff_row = history_df.loc[history_df["time"] == cutoff]
    if cutoff_row.empty:
        cutoff_row = history_df.iloc[-1:]
    cutoff_row = cutoff_row.iloc[0]
    platform_aqi = make_prediction_point(rf_aqi, cutoff_row)
    platform_pm25 = make_prediction_point(rf_pm, cutoff_row)
    platform_temp = make_prediction_point(hgb_temp, cutoff_row)
    platform_wind = make_prediction_point(hgb_wind, cutoff_row)

    future_weather = weather_df[weather_df["time"] > cutoff].copy()
    future_aq = air_df[air_df["time"] > cutoff].copy()
    target_time = cutoff + timedelta(hours=24)
    forecast_aqi_24 = future_aq.loc[future_aq["time"] == target_time, "us_aqi"]
    forecast_temp_24 = future_weather.loc[future_weather["time"] == target_time, "temperature_2m"]
    forecast_wind_24 = future_weather.loc[future_weather["time"] == target_time, "wind_speed_10m"]
    forecast_aqi_24 = float(forecast_aqi_24.iloc[0]) if not forecast_aqi_24.empty else np.nan
    forecast_temp_24 = float(forecast_temp_24.iloc[0]) if not forecast_temp_24.empty else np.nan
    forecast_wind_24 = float(forecast_wind_24.iloc[0]) if not forecast_wind_24.empty else np.nan
    blend_aqi = None if not is_valid_number(platform_aqi) or not is_valid_number(forecast_aqi_24) else 0.5 * platform_aqi + 0.5 * forecast_aqi_24
    blend_temp = None if not is_valid_number(platform_temp) or not is_valid_number(forecast_temp_24) else 0.5 * platform_temp + 0.5 * forecast_temp_24

    st.subheader("24-hour ML predictions")
    st.write(
        "The platform trains on the last 7 days, predicts 24 hours ahead, and compares that prediction to the current Open-Meteo 24h forecast."
    )
    metrics_cols = st.columns(3)
    metrics_cols[0].metric("Platform US AQI @ +24h", f"{platform_aqi:.0f}" if platform_aqi is not None else "N/A")
    metrics_cols[1].metric("Platform temp @ +24h", f"{platform_temp:.1f} °C" if platform_temp is not None else "N/A")
    metrics_cols[2].metric("Platform wind @ +24h", f"{platform_wind:.1f} m/s" if platform_wind is not None else "N/A")

    if not np.isnan(forecast_aqi_24):
        st.info(f"Open-Meteo baseline US AQI at +24h is {forecast_aqi_24:.0f}. Blend is {blend_aqi:.0f} if available.")

    aq_chart_df = pd.concat(
        [
            future_aq[future_aq["time"] <= cutoff + timedelta(hours=48)][["time", "us_aqi"]].assign(source="Open-Meteo baseline"),
            pd.DataFrame({"time": [target_time], "us_aqi": [platform_aqi], "source": ["Platform ML (24h)"]}),
        ],
        ignore_index=True,
    ).rename(columns={"us_aqi": "value"})
    st.subheader("AQI next 48h")
    st.altair_chart(build_altair_line_chart(aq_chart_df, "Open-Meteo vs Platform AQI", "US AQI"), use_container_width=True)

    weather_chart_df = pd.concat(
        [
            future_weather[future_weather["time"] <= cutoff + timedelta(hours=48)][["time", "temperature_2m"]].assign(source="Open-Meteo temperature"),
            pd.DataFrame({"time": [target_time], "temperature_2m": [platform_temp], "source": ["Platform ML temp (24h)"]}),
        ],
        ignore_index=True,
    ).rename(columns={"temperature_2m": "value"})
    st.subheader("Temperature next 48h")
    st.altair_chart(build_altair_line_chart(weather_chart_df, "Open-Meteo vs Platform temperature", "Temperature (°C)"), use_container_width=True)

    wind_chart_df = pd.concat(
        [
            future_weather[future_weather["time"] <= cutoff + timedelta(hours=48)][["time", "wind_speed_10m"]].assign(source="Open-Meteo wind"),
            pd.DataFrame({"time": [target_time], "wind_speed_10m": [platform_wind], "source": ["Platform ML wind (24h)"]}),
        ],
        ignore_index=True,
    ).rename(columns={"wind_speed_10m": "value"})
    st.subheader("Wind speed next 48h")
    st.altair_chart(build_altair_line_chart(wind_chart_df, "Open-Meteo vs Platform wind speed", "Wind speed (m/s)"), use_container_width=True)

    st.markdown("---")
    st.subheader("Live model summary")
    st.write(
        "This live view uses 7 days of hourly history and a Random Forest / HistGradientBoosting training pipeline."
    )
    with st.expander("Why these models?"):
        st.write(
            "Random Forest is widely used in air quality prediction research for PM2.5/AQI, while HistGradientBoosting is a lightweight tree-based regressor suited for temperature and wind speed."
        )


def render_backtest_mode(latitude: float, longitude: float, model_choice: str) -> None:
    st.header("Backtest: predict from a past cutoff")
    cutoff_date = st.date_input("Cutoff date", value=date.today() - timedelta(days=3), max_value=date.today())
    cutoff_time = st.time_input("Cutoff hour", value=time(12, 0))
    cutoff = datetime.combine(cutoff_date, cutoff_time)
    if cutoff > datetime.utcnow():
        st.error("Cutoff cannot be in the future.")
        return
    with st.spinner("Loading backtest data from Open-Meteo..."):
        start_date = (cutoff - timedelta(days=7)).date().isoformat()
        end_date = (cutoff + timedelta(days=2)).date().isoformat()
        air_df = fetch_open_meteo_air_quality(latitude, longitude, forecast_days=2, past_days=7, start_date=start_date, end_date=end_date)
        weather_df = fetch_open_meteo_weather(latitude, longitude, model_choice, forecast_days=2, past_days=7, start_date=start_date, end_date=end_date)

    merged_df = merge_history_data(air_df, weather_df)
    if cutoff not in merged_df["time"].values:
        st.warning("The requested cutoff time is not available in the returned Open-Meteo history. Please try a different hour or location.")
        return
    history_df = merged_df[merged_df["time"] <= cutoff].copy()
    actual_time = cutoff + timedelta(hours=24)
    actual_row = merged_df[merged_df["time"] == actual_time]
    if actual_row.empty:
        st.warning("The actual 24-hour target value is not available in the Open-Meteo series. Please choose a cutoff with at least 24 hours of following data.")
        return

    rf_aqi, rf_pm = train_air_quality_models(history_df)
    hgb_temp, hgb_wind = train_weather_models(history_df)
    cutoff_row = history_df.loc[history_df["time"] == cutoff].iloc[0]
    platform_aqi = make_prediction_point(rf_aqi, cutoff_row)
    platform_pm25 = make_prediction_point(rf_pm, cutoff_row)
    platform_temp = make_prediction_point(hgb_temp, cutoff_row)
    platform_wind = make_prediction_point(hgb_wind, cutoff_row)

    try:
        forecast_df = fetch_historical_forecast(
            latitude,
            longitude,
            hourly=",".join(["us_aqi", "pm2_5", "temperature_2m", "wind_speed_10m"]),
            start_date=(cutoff - timedelta(days=1)).date().isoformat(),
            end_date=(cutoff + timedelta(days=2)).date().isoformat(),
            models=model_choice,
        )
    except Exception:
        forecast_df = pd.DataFrame()

    baseline_aqi = None
    baseline_temp = None
    baseline_wind = None
    if not forecast_df.empty and actual_time in forecast_df["time"].values:
        row = forecast_df.loc[forecast_df["time"] == actual_time].iloc[0]
        baseline_aqi = row.get("us_aqi", np.nan)
        baseline_temp = row.get("temperature_2m", np.nan)
        baseline_wind = row.get("wind_speed_10m", np.nan)

    actual_row = actual_row.iloc[0]
    st.subheader("Prediction summary at T+24h")
    summary = pd.DataFrame(
        [
            {
                "Label": "Actual",
                "US AQI": f"{actual_row['us_aqi']:.0f}",
                "Temperature (°C)": f"{actual_row['temperature_2m']:.1f}",
                "Wind (m/s)": f"{actual_row['wind_speed_10m']:.1f}",
            },
            {
                "Label": "Platform ML",
                "US AQI": f"{platform_aqi:.0f}" if platform_aqi is not None else "N/A",
                "Temperature (°C)": f"{platform_temp:.1f}" if platform_temp is not None else "N/A",
                "Wind (m/s)": f"{platform_wind:.1f}" if platform_wind is not None else "N/A",
            },
            {
                "Label": "Open-Meteo baseline",
                "US AQI": f"{baseline_aqi:.0f}" if baseline_aqi is not None and not np.isnan(baseline_aqi) else "N/A",
                "Temperature (°C)": f"{baseline_temp:.1f}" if baseline_temp is not None and not np.isnan(baseline_temp) else "N/A",
                "Wind (m/s)": f"{baseline_wind:.1f}" if baseline_wind is not None and not np.isnan(baseline_wind) else "N/A",
            },
        ]
    )
    st.table(summary)

    errors = {
        "US AQI": compute_errors(actual_row["us_aqi"], platform_aqi),
        "Temperature": compute_errors(actual_row["temperature_2m"], platform_temp),
    }
    st.subheader("Prediction error")
    metric_rows = []
    for name, (mae, rmse) in errors.items():
        metric_rows.append(
            {
                "Variable": name,
                "MAE": f"{mae:.2f}" if mae is not None else "N/A",
                "RMSE": f"{rmse:.2f}" if rmse is not None else "N/A",
            }
        )
    st.table(pd.DataFrame(metric_rows))

    backtest_chart_df = pd.concat(
        [
            merged_df[(merged_df["time"] >= cutoff - timedelta(days=1)) & (merged_df["time"] <= actual_time + timedelta(hours=1))][["time", "us_aqi"]].assign(source="Actual US AQI"),
            pd.DataFrame({"time": [actual_time], "us_aqi": [platform_aqi], "source": ["Platform ML @+24h"]}),
            pd.DataFrame({"time": [actual_time], "us_aqi": [baseline_aqi], "source": ["Open-Meteo baseline @+24h"]}),
        ],
        ignore_index=True,
    ).rename(columns={"us_aqi": "value"})
    st.subheader("Backtest AQI timeline")
    st.altair_chart(build_altair_line_chart(backtest_chart_df, "Backtest actual vs predicted US AQI", "US AQI"), use_container_width=True)

    st.markdown(f"**Cutoff T:** {cutoff.isoformat()}  |  **Target T+24:** {actual_time.isoformat()}")
    st.write(
        "Backtest uses only data before the cutoff, predicts 24 hours into the future, and compares that prediction to the held-out actual hour." 
        "Open-Meteo baseline is reconstructed from the historical forecast API when available."
    )


def main() -> None:
    st.title("Air Index + Weather Prediction Platform")
    st.write(
        "A Streamlit app using Open-Meteo air quality and weather data plus lightweight ML models to forecast 24 hours ahead and backtest decisions from a past cutoff."
    )
    show_about_section()
    mode = st.sidebar.radio("Application mode", ["Live forecast", "Backtest"])
    city = st.sidebar.selectbox("Select a city", list(CITY_COORDINATES.keys()), index=0)
    latitude, longitude = get_coordinate_inputs(city)
    model_choice = st.sidebar.selectbox("Open-Meteo model", ["best_match", "ecmwf_ifs", "gfs_seamless"], index=0)
    st.sidebar.write("Data source: Open-Meteo free APIs; no paid keys required.")

    if latitude is None or longitude is None:
        st.error("Please provide latitude and longitude for the selected location.")
        return

    if mode == "Live forecast":
        render_live_mode(latitude, longitude, model_choice)
    else:
        render_backtest_mode(latitude, longitude, model_choice)

    with st.expander("Deployment notes and data attribution"):
        st.markdown(
            "- Live and backtest data are fetched from Open-Meteo public APIs."
            "\n- The platform uses Random Forest for AQI/PM2.5 and HistGradientBoosting for temperature and wind."
            "\n- Backtest mode uses only data before the selected cutoff T and evaluates the held-out hour at T+24."
        )
        st.markdown(
            "- If the historical forecast baseline is unavailable for a selected time, the app will show the platform prediction and actual values from the recorded series."
        )


if __name__ == "__main__":
    main()
