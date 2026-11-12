import pandas as pd
import requests
import os

# set data directory
data_dir = r'D:\Rakesh_project\dataset\processed'

# 1. load demand data
df_demand = pd.read_csv(os.path.join(data_dir, 'clean_hourly_demand_2026.csv'))
df_demand['date'] = pd.to_datetime(df_demand['date'])

# recalculate temporal features
df_demand['day_of_week'] = df_demand['date'].dt.day_of_week
df_demand['month'] = df_demand['date'].dt.month
df_demand['is_weekend'] = df_demand['day_of_week'].apply(lambda x: 1 if x >= 5 else 0)

print("Fetching historical weather data for London...")
# 2. fetch weather data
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

df_weather['date'] = pd.to_datetime(df_weather['datetime'].dt.date)
df_weather['hour'] = df_weather['datetime'].dt.hour
df_weather = df_weather.drop(columns=['datetime'])

print("Merging demand and weather data...")
# 4. merge datasets
df_final = pd.merge(df_demand, df_weather, on=['date', 'hour'], how='left')

# 5. one-hot encoding
df_final = pd.get_dummies(df_final, columns=['day_of_week', 'month'], drop_first=True)

# export
ml_file = os.path.join(data_dir, 'ml_ready_data.csv')
df_final.to_csv(ml_file, index=False)
print(f"Master dataset ready for modeling: {ml_file}")