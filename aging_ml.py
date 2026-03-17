import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor

df = pd.read_csv("../aging_dataset.csv")

def func(t, a, b, D0):
    return a * t**b + D0

rows = []

N = 120     # Number of curve-fitted waveform points
LAG = 5     # How far back the time series goes

for _, row in df.iterrows():

    a = row["a"]
    b = row["b"]

    if not np.isfinite(a) or not np.isfinite(b):
        continue

    D0 = row["D1"]

    voltage = row["Voltage"]
    temp = row["Temperature"]

    time = np.linspace(0.0, 20.0, N)

    Delay = func(time, a, b, D0)

    if not np.all(np.isfinite(Delay)):
        continue

    for i in range(LAG, len(time)):
        rows.append({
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

print(time_series_df)

X = time_series_df.drop(columns="target")
y = time_series_df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\nEvaluation Metrics:")
print(f"MAE  : {mae:.3e}")
print(f"RMSE : {rmse:.3e}")
print(f"R^2   : {r2:.6f}")


# -------------------------
# Time-series plots (per variation)
# -------------------------
print("\nPlotting example reconstructions...")

sample_rows = df.sample(3, random_state=42)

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

    for i in range(5, len(t_vals)):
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

        pred = model.predict(features)[0]
        D_pred.append(pred)

    t_plot = t_vals[5:]
    D_true_plot = D_true[5:]

    plt.figure()
    plt.plot(t_plot, D_true_plot, label="True (from model)")
    plt.plot(t_plot, D_pred, linestyle="--", label="Predicted")
    plt.xlabel("Time")
    plt.ylabel("Delay")
    plt.title(f"Variation {row['variation_id']}")
    plt.legend()
    plt.grid()
    plt.show()