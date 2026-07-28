# Air Index + Weather Prediction Platform

A Streamlit app that uses Open-Meteo air quality and weather APIs plus research-backed machine learning to forecast 24 hours ahead and backtest predictions from a past cutoff.

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io)

## Project goal

- Provide a free deployment-ready platform for live air quality and weather prediction.
- Use Open-Meteo for baseline forecasts and hourly history.
- Add an ML prediction layer with Random Forest for AQI/PM2.5 and HistGradientBoosting for temperature/wind.
- Support backtesting from a past cutoff time T and compare predictions at T+24h against actual observations.

## Model choices

- **Air quality:** Random Forest Regressor trained on lagged AQI/PM2.5, weather features, and time features. This mirrors literature that ranks RF highly for PM2.5 and notes RF–LSTM hybrids as a strong future enhancement.
- **Weather:** HistGradientBoostingRegressor for temperature_2m and wind_speed_10m, using the same hourly history pattern.
- **Baselines:** Open-Meteo forecast values from the Air Quality and Weather Forecast APIs, plus historical forecast alignment for backtest comparisons.

## Local run

```bash
python -m pip install -U pip
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

Or with `uv` if available:

```bash
uv sync
uv run streamlit run streamlit_app.py
```

## Streamlit Community Cloud deploy

1. Push this repository to GitHub.
2. Open https://share.streamlit.io and sign in with GitHub.
3. Choose the repo and branch, set the entrypoint to `streamlit_app.py`.
4. Ensure Python 3.10+ is selected and `pyproject.toml` / `requirements.txt` is used for dependencies.
5. Deploy without any secrets or paid API keys.

## App features

- Live forecast mode with current US AQI, PM2.5, temperature, wind, and 48-hour charts.
- Backtest mode where users select a past cutoff T and compare Platform ML predictions, Open-Meteo baseline forecasts, and actual observations at T+24.
- Error reporting with MAE and RMSE for AQI and temperature.

## Limitations

- No paid APIs or user accounts are required.
- The app uses Open-Meteo free tier endpoints and may be limited by API availability.
- RF and HGB models are lightweight; this is an MVP without full deep-learning sequence models.
- Historical baseline forecasting is reconstructed using Open-Meteo historical forecast data when available.

## Data attribution

- Air quality data from Open-Meteo Air Quality API.
- Weather forecasts from Open-Meteo Forecast API and Historical Forecast API.
- No API keys are required for this version.

## Disclaimer

This app is a prototype for research-backed forecasting and does not guarantee operational accuracy. Use ambient information responsibly and always compare platform predictions with official sources.
