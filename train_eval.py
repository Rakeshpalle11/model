import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
import numpy as np

# load the prepared dataset
data_dir = r'dataset/processed'
results_dir = r'results'
ml_file = os.path.join(data_dir, 'ml_ready_data.csv')
df_final = pd.read_csv(ml_file)

# clean missing weather rows so linear regression doesnt crash
df_final = df_final.dropna()

print("\n--- Starting Machine Learning Pipeline ---")

# 1. define features (X) and target (y)
X = df_final.drop(columns=['date', 'start_station_name', 'total_rentals'])
y = df_final['total_rentals']

# 2. chronological train-test split (train: jan-apr, test: may)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

print(f"Training set size: {len(X_train)} | Test set size: {len(X_test)}")

# 3. initialize models
models = {
    "Baseline (Linear Regression)": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1),
    "XGBoost": XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42)
}

# 4. train and evaluate
results = {}
for name, model in models.items():
    print(f"Training {name}...")
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    # calculate metrics
    mae = mean_absolute_error(y_test, predictions)
    rmse = root_mean_squared_error(y_test, predictions)

    results[name] = {'MAE': mae, 'RMSE': rmse}

# 5. display results and Save results to a file
print("\n--- Model Evaluation Results ---")
for name, metrics in results.items():
    print(f"{name}:")
    print(f"  MAE: {metrics['MAE']:.2f} bikes")
    print(f"  RMSE: {metrics['RMSE']:.2f} bikes\n")


os.makedirs(results_dir, exist_ok=True)

# Convert the dictionary into a Pandas DataFrame
df_results = pd.DataFrame(results).T
df_results.index.name = 'Model'
df_results = df_results.reset_index()

# Export to CSV
results_file = os.path.join(results_dir, 'model_metrics.csv')
df_results.to_csv(results_file, index=False)

print(f"Metrics successfully saved to: {results_file}")