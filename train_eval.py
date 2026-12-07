import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from xgboost import XGBRegressor

# dynamic project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'dataset', 'processed')
MODELS_DIR = os.path.join(BASE_DIR, 'saved_models')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
PLOTS_DIR = os.path.join(RESULTS_DIR, 'plots')

for folder in [MODELS_DIR, RESULTS_DIR, PLOTS_DIR]:
    os.makedirs(folder, exist_ok=True)

# 1. load data
ml_file = os.path.join(DATA_DIR, 'ml_ready_data.csv')
df_final = pd.read_csv(ml_file).dropna()

meta_cols = ['date', 'hour', 'start_station_id', 'start_station_name', 'total_rentals']
X = df_final.drop(columns=['date', 'start_station_name', 'total_rentals'])
y = df_final['total_rentals']

# 2. chronological 80/20 split
split_idx = int(len(df_final) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
df_test_meta = df_final.iloc[split_idx:][meta_cols].copy()

print(f"Train size: {len(X_train)} | Test size: {len(X_test)}")

# 3. tune xgboost with time-series cv
print("Tuning XGBoost...")
tscv = TimeSeriesSplit(n_splits=3)

xgb_param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [4, 6, 8],
    'learning_rate': [0.05, 0.1, 0.15],
    'subsample': [0.8, 1.0]
}

xgb_search = RandomizedSearchCV(
    estimator=XGBRegressor(tree_method='hist', random_state=42, n_jobs=-1),
    param_distributions=xgb_param_grid,
    n_iter=6,
    scoring='neg_mean_absolute_error',
    cv=tscv,
    verbose=1,
    random_state=42,
    n_jobs=-1
)
xgb_search.fit(X_train, y_train)
best_xgb = xgb_search.best_estimator_
print(f"Best XGBoost params: {xgb_search.best_params_}")

# 4. initialize models
models = {
    "Baseline (Linear Regression)": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=50, max_depth=15, random_state=42, n_jobs=-1),
    "XGBoost (Default)": XGBRegressor(n_estimators=100, learning_rate=0.1, tree_method='hist', random_state=42, n_jobs=-1),
    "XGBoost (Tuned)": best_xgb
}

# 5. train, evaluate, and save models
results = {}
all_predictions = {}

for name, model in models.items():
    print(f"Training {name}...")
    if name != "XGBoost (Tuned)":
        model.fit(X_train, y_train)

    preds = model.predict(X_test)
    all_predictions[name] = preds

    mae = mean_absolute_error(y_test, preds)
    rmse = root_mean_squared_error(y_test, preds)
    results[name] = {'MAE': round(mae, 4), 'RMSE': round(rmse, 4)}

    safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    model_path = os.path.join(MODELS_DIR, f"{safe_name}.joblib")
    joblib.dump(model, model_path)

# 6. save metrics to csv
df_results = pd.DataFrame(results).T
df_results.index.name = 'Model'
df_results = df_results.reset_index()

results_file = os.path.join(RESULTS_DIR, 'model_metrics.csv')
df_results.to_csv(results_file, index=False)
print("\nModel Evaluation Results:")
print(df_results.to_string(index=False))

best_model_name = df_results.loc[df_results['MAE'].idxmin(), 'Model']
best_model = models[best_model_name]
best_preds = all_predictions[best_model_name]

# 7. generate plots
sns.set_theme(style="whitegrid")

# model comparison bar chart
df_melted = df_results.melt(id_vars='Model', value_vars=['MAE', 'RMSE'], var_name='Metric', value_name='Error (Bikes)')
plt.figure(figsize=(10, 6))
ax = sns.barplot(data=df_melted, x='Model', y='Error (Bikes)', hue='Metric', palette='viridis')
plt.title('Model Comparison (MAE vs RMSE)', fontsize=13)
plt.xticks(rotation=15)
for container in ax.containers:
    ax.bar_label(container, fmt='%.2f', padding=3)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, '1_model_benchmark.png'), dpi=300)
plt.close()

# actual vs predicted for busiest station (1 week)
df_test_meta['predicted'] = best_preds
top_station_id = df_test_meta.groupby('start_station_id')['total_rentals'].sum().idxmax()
station_df = df_test_meta[df_test_meta['start_station_id'] == top_station_id].head(168).copy()
station_name = station_df['start_station_name'].iloc[0]

plt.figure(figsize=(14, 6))
plt.plot(range(len(station_df)), station_df['total_rentals'], label='Actual', color='#1f77b4', linewidth=2)
plt.plot(range(len(station_df)), station_df['predicted'], label=f'Predicted ({best_model_name})', color='#d62728', linestyle='--', linewidth=2)
plt.title(f'1-Week Hourly Demand: {station_name} (ID: {top_station_id})', fontsize=13)
plt.xlabel('Hours')
plt.ylabel('Rentals per Hour')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, '2_actual_vs_predicted_1week.png'), dpi=300)
plt.close()

# feature importance
if hasattr(best_model, 'feature_importances_'):
    importances = pd.Series(best_model.feature_importances_, index=X.columns).sort_values(ascending=False).head(15)
    plt.figure(figsize=(10, 7))
    sns.barplot(x=importances.values, y=importances.index, palette='magma', hue=importances.index, legend=False)
    plt.title(f'Top 15 Features ({best_model_name})', fontsize=13)
    plt.xlabel('Importance')
    plt.ylabel('Feature')
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, '3_feature_importance.png'), dpi=300)
    plt.close()

# residual distribution
residuals = y_test - best_preds
plt.figure(figsize=(10, 6))
sns.histplot(residuals, bins=60, kde=True, color='#2ca02c')
plt.axvline(0, color='red', linestyle='--', linewidth=1.5, label='Zero Error')
plt.xlim(-15, 15)
plt.title(f'Residual Distribution ({best_model_name})', fontsize=13)
plt.xlabel('Error (Actual - Predicted)')
plt.ylabel('Frequency')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, '4_residual_distribution.png'), dpi=300)
plt.close()

print(f"Plots saved to: {PLOTS_DIR}")