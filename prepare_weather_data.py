import os
import requests
import pandas as pd

# dynamic project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'dataset', 'processed')

# 1. load demand data
print("Loading cleaned hourly cycle demand data...")
demand_file = os.path.join(DATA_DIR, 'clean_hourly_demand_2026.csv')
df_demand = pd.read_csv(demand_file)
df_demand['date'] = pd.to_datetime(df_demand['date'])

# recalculate temporal features
df_demand['day_of_week'] = df_demand['date'].dt.dayofweek
df_demand['month'] = df_demand['date'].dt.month
df_demand['is_weekend'] = df_demand['day_of_week'].apply(lambda x: 1 if x >= 5 else 0)

# 2. fetch weather data
print("Fetching historical weather data for London...")
url = (
    "https://archive-api.open-meteo.com/v1/archive?"
    "latitude=51.5074&longitude=-0.1278"
    "&start_date=2026-01-01&end_date=2026-05-31"
    "&hourly=temperature_2m,precipitation,wind_speed_10m"
)
response = requests.get(url).json()

# 3. parse weather json
df_weather = pd.DataFrame({
    'datetime': pd.to_datetime(response['hourly']['time']),
    'temperature': response['hourly']['temperature_2m'],
    'precipitation': response['hourly']['precipitation'],
    'wind_speed': response['hourly']['wind_speed_10m']
})
df_weather['date'] = df_weather['datetime'].dt.normalize()
df_weather['hour'] = df_weather['datetime'].dt.hour
df_weather = df_weather.drop(columns=['datetime'])

# 4. merge demand and weather
print("Merging demand and weather data...")
df_final = pd.merge(df_demand, df_weather, on=['date', 'hour'], how='left')

# 5. add lag and rolling features per station
print("Adding lag features...")
df_final = df_final.sort_values(by=['start_station_id', 'date', 'hour'])

grouped = df_final.groupby('start_station_id')['total_rentals']
df_final['lag_1h'] = grouped.shift(1)
df_final['lag_24h'] = grouped.shift(24)
df_final['lag_168h'] = grouped.shift(168)
df_final['rolling_mean_3h'] = grouped.transform(lambda x: x.shift(1).rolling(window=3).mean())

df_final = df_final.dropna()

# 6. one-hot encoding
df_final = pd.get_dummies(df_final, columns=['day_of_week', 'month'], drop_first=True)

# sort chronologically before saving
df_final = df_final.sort_values(by=['date', 'hour', 'start_station_id']).reset_index(drop=True)

# export
ml_file = os.path.join(DATA_DIR, 'ml_ready_data.csv')
df_final.to_csv(ml_file, index=False)
print(f"Saved: {ml_file} | Shape: {df_final.shape}")