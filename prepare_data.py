import pandas as pd
import glob
import os

# set paths
input_path = r'C:\Users\sunny\Documents\Project\model\dataset\2026'
output_dir = r'C:\Users\sunny\Documents\Project\model\dataset\processed'

# create output directory if it doesn't exist
os.makedirs(output_dir, exist_ok=True)

all_csv_files = glob.glob(os.path.join(input_path, "*.csv"))
print(f"Merging {len(all_csv_files)} files...")

# load and concatenate
df_list = [pd.read_csv(file) for file in all_csv_files]
df_master = pd.concat(df_list, ignore_index=True)
print(f"Total rows: {len(df_master)}")

# clean headers
df_master.columns = df_master.columns.str.strip().str.lower().str.replace(' ', '_')

# standardise station columns
rename_map = {
    'start_station_number': 'start_station_id',
    'start_station': 'start_station_name'
}
df_master = df_master.rename(columns=rename_map)

print("Processing dates...")
# parse dates and drop nulls
df_master['start_date'] = pd.to_datetime(df_master['start_date'], errors='coerce')
df_master = df_master.dropna(subset=['start_date'])

# extract time features for models
df_master['hour'] = df_master['start_date'].dt.hour
df_master['day_of_week'] = df_master['start_date'].dt.day_of_week
df_master['month'] = df_master['start_date'].dt.month
df_master['is_weekend'] = df_master['day_of_week'].apply(lambda x: 1 if x >= 5 else 0)

print("Aggregating hourly demand...")
# group by station and hour to get target variable
hourly_demand = df_master.groupby(
    [df_master['start_date'].dt.date, 'hour', 'start_station_id', 'start_station_name']
).size().reset_index(name='total_rentals')

hourly_demand = hourly_demand.rename(columns={'start_date': 'date'})

# export clean data to the new processed folder
output_file = os.path.join(output_dir, 'clean_hourly_demand_2026.csv')
hourly_demand.to_csv(output_file, index=False)

print(f"Saved to {output_file}")
print(hourly_demand.head())
print(hourly_demand.tail())