import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("/CASNFSHOME2/home/kvarakliotis/work/Aging/Machine_Learning/aging_dataset.csv")

def func(t, a, b, D0):
    return a * t**b + D0

N = 120     # Number of curve-fitted waveform points
LAG = 5     # Time-lag features


train_path_id = 0  # train on this path
print(f"Training on Path ID: {train_path_id}")

rows = []
for _, row in df.iterrows():
    a = row["a"]
    b = row["b"]

    if not np.isfinite(a) or not np.isfinite(b):
        continue

    D0 = row["D1"]
    voltage = row["Voltage"]
    temp = row["Temperature"]
    path_id = row["Path_id"]

    time = np.linspace(0.0, 20.0, N)
    Delay = func(time, a, b, D0)

    if not np.all(np.isfinite(Delay)):
        continue

    for i in range(LAG, len(time)):
        rows.append({
            "Path_id": path_id,
            "t": time[i],
            "Voltage": voltage,
            "Temperature": temp,
            "D_t-5": Delay[i-5],
            "D_t-4": Delay[i-4],
            "D_t-3": Delay[i-3],
            "D_t-2": Delay[i-2],
            "D_t-1": Delay[i-1],
            "target": Delay[i]
        })

time_series_df = pd.DataFrame(rows)
print("Full dataset shape:", time_series_df.shape)

train_df = time_series_df[time_series_df["Path_id"].isin([train_path_id, 1])].copy()
test_df = time_series_df[~time_series_df["Path_id"].isin([train_path_id, 1])].copy()
print(train_df)

print(f"Train shape: {train_df.shape}, Test shape: {test_df.shape}")

X_train = train_df.drop(columns=["target", "Path_id"])
y_train = train_df["target"]

X_test = test_df.drop(columns=["target", "Path_id"])
y_test = test_df["target"]


# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = RandomForestRegressor(random_state=42, n_jobs=-1)
model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)

# General Metrics
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\nEvaluation Metrics (Train on Path_id={}):".format(train_path_id))
print(f"MAE  : {mae:.3e}")
print(f"RMSE : {rmse:.3e}")
print(f"R²   : {r2:.6f}")

# R squared per path
for pid in test_df["Path_id"].unique():
    subset = test_df[test_df["Path_id"] == pid]
    X_sub = scaler.transform(subset.drop(columns=["target", "Path_id"]))
    y_sub = subset["target"]
    y_sub_pred = model.predict(X_sub)
    r2_path = r2_score(y_sub, y_sub_pred)
    print(f"Path_id {pid}: R² = {r2_path:.3f}")

plt.figure()
plt.scatter(y_test, y_pred, alpha=0.7, s=20)
min_val = min(y_test.min(), y_pred.min())
max_val = max(y_test.max(), y_pred.max())
plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label="Perfect Prediction")
plt.xlabel("Actual Delay")
plt.ylabel("Predicted Delay")
plt.title(f"Predicted vs Actual Delay (Train Path_id={train_path_id})")
plt.legend()
plt.grid()
plt.show()

# Example reconstructions
print("\nPlotting example reconstructions...")

sample_rows = df[df["Path_id"] != train_path_id].sample(10, random_state=42)

for _, row in sample_rows.iterrows():
    a = row["a"]
    b = row["b"]
    if not np.isfinite(a) or not np.isfinite(b):
        continue
    D0 = row["D1"]
    voltage = row["Voltage"]
    temp = row["Temperature"]

    t_vals = np.linspace(0, 20, N)
    D_true = func(t_vals, a, b, D0)

    D_pred = []

    for i in range(LAG, len(t_vals)):
        features = np.array([
            t_vals[i],
            voltage,
            temp,
            D_true[i-5],
            D_true[i-4],
            D_true[i-3],
            D_true[i-2],
            D_true[i-1]
        ]).reshape(1, -1)

        # Scale features
        features_scaled = scaler.transform(features)
        pred = model.predict(features_scaled)[0]
        D_pred.append(pred)

    t_plot = t_vals[LAG:]
    D_true_plot = D_true[LAG:]

    plt.figure()
    plt.plot(t_plot, D_true_plot, label="Actual (Curve-Fit)")
    plt.plot(t_plot, D_pred, linestyle="--", label="Predicted")
    plt.xlabel("Time")
    plt.ylabel("Delay")
    plt.title(f"Variation {row['variation_id']} (Path_id={row['Path_id']}, Noise = {row['Noise']}) ")
    plt.legend()
    plt.grid()
    plt.show()