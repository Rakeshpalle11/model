import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping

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

X = df_final.drop(columns=['date', 'start_station_name', 'total_rentals'])
y = df_final['total_rentals'].values

# 2. chronological 80/20 split
split_idx = int(len(df_final) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]

# 3. scale features (fit on train only)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# save scaler for future inference
joblib.dump(scaler, os.path.join(MODELS_DIR, 'lstm_scaler.joblib'))

# reshape to 3d tensor: (samples, time_steps, features)
X_train_reshaped = X_train_scaled.reshape((X_train_scaled.shape[0], 1, X_train_scaled.shape[1]))
X_test_reshaped = X_test_scaled.reshape((X_test_scaled.shape[0], 1, X_test_scaled.shape[1]))

# 4. build lstm model
model = Sequential([
    Input(shape=(1, X_train_scaled.shape[1])),
    LSTM(64, return_sequences=False),
    Dropout(0.2),
    Dense(32, activation='relu'),
    Dense(1)
])

model.compile(optimizer='adam', loss='mse', metrics=['mae'])

# stop early if validation loss stops improving
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True
)

# 5. train model
print("Training LSTM...")
history = model.fit(
    X_train_reshaped, y_train,
    epochs=20,
    batch_size=512,
    validation_split=0.1,
    callbacks=[early_stop],
    verbose=1
)

# 6. evaluate model
predictions = model.predict(X_test_reshaped).flatten()
mae = mean_absolute_error(y_test, predictions)
rmse = root_mean_squared_error(y_test, predictions)

print(f"\nLSTM Evaluation Results:")
print(f"  MAE: {mae:.2f} bikes")
print(f"  RMSE: {rmse:.2f} bikes")

# 7. save model
model_path = os.path.join(MODELS_DIR, 'lstm_model.keras')
model.save(model_path)
print(f"Saved model: {model_path}")

# 8. update model_metrics.csv
results_file = os.path.join(RESULTS_DIR, 'model_metrics.csv')
lstm_row = pd.DataFrame([{'Model': 'LSTM', 'MAE': round(mae, 4), 'RMSE': round(rmse, 4)}])

if os.path.exists(results_file):
    df_results = pd.read_csv(results_file)
    df_results = df_results[df_results['Model'] != 'LSTM']
    df_results = pd.concat([df_results, lstm_row], ignore_index=True)
else:
    df_results = lstm_row

df_results.to_csv(results_file, index=False)
print(f"Updated metrics: {results_file}")

# 9. save training vs validation loss curve
plt.figure(figsize=(10, 6))
plt.plot(history.history['loss'], label='Train Loss (MSE)', linewidth=2)
plt.plot(history.history['val_loss'], label='Validation Loss (MSE)', linestyle='--', linewidth=2)
plt.title('LSTM Training vs Validation Loss', fontsize=13)
plt.xlabel('Epoch')
plt.ylabel('Mean Squared Error')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, '5_lstm_loss_curve.png'), dpi=300)
plt.close()

print(f"Loss curve saved to: {PLOTS_DIR}")