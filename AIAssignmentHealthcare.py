"""
Move-Out Ireland – SHA09 Monthly Medical Reserve Forecast
Source: CSO SHA09.csv
Population assumption: 5,100,000
Forecast method: Ordinary Least Squares Linear Regression

Run from a directory containing SHA09.csv:
    python healthcare_model_updated.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

POPULATION = 5_100_000
CSV_FILE = "SHA09.csv"
CHART_FILE = "SHA09_medical_reserve_forecast.png"

# 1. Load and filter the official CSO dataset
dataset = pd.read_csv(CSV_FILE)
dataset.columns = [column.strip() for column in dataset.columns]

dataset_filtered = dataset[
    dataset["Type of Financing Scheme"].str.contains(
        "Household Out-of-Pocket Payments", na=False
    )
    & (
        dataset["Revenue of Financing Scheme"]
        == "All Revenues (FS.1 - FS.6)"
    )
].copy()

# 2. Clean selected fields and calculate monthly reserve per person
dataset_clean = (
    dataset_filtered[["Year", "VALUE"]]
    .dropna()
    .sort_values("Year")
    .copy()
)
dataset_clean["Year"] = pd.to_numeric(dataset_clean["Year"])
dataset_clean["Monthly_Medical_Reserve"] = (
    dataset_clean["VALUE"] * 1_000_000 / POPULATION
) / 12

print("Raw dataset shape:", dataset.shape)
print("Filtered dataset shape:", dataset_filtered.shape)
print("Cleaned dataset shape:", dataset_clean[["Year", "VALUE", "Monthly_Medical_Reserve"]].shape)
print("\nDescriptive statistics:")
print(dataset_clean["Monthly_Medical_Reserve"].agg(["mean", "min", "max"]))

# 3. Chronological holdout evaluation (same split as original script)
X = dataset_clean[["Year"]]
y = dataset_clean["Monthly_Medical_Reserve"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=False
)
evaluation_model = LinearRegression()
evaluation_model.fit(X_train, y_train)
test_predictions = evaluation_model.predict(X_test)

print("\nChronological holdout evaluation:")
print("Training observations:", len(X_train))
print("Testing observations:", len(X_test))
print("MAE (€):", mean_absolute_error(y_test, test_predictions))
print("RMSE (€):", np.sqrt(mean_squared_error(y_test, test_predictions)))
print("R-squared:", r2_score(y_test, test_predictions))

# 4. Refit on all observed years before producing future estimates
final_model = LinearRegression()
final_model.fit(X, y)

forecast_years = pd.DataFrame({"Year": [2025, 2026, 2027, 2028]})
forecast_years["Predicted_Monthly_Medical_Reserve"] = (
    final_model.predict(forecast_years[["Year"]])
)

print("\nForecasts (exploratory estimates, not CSO observations):")
print(forecast_years.to_string(index=False))

# 5. Plot observed history and model forecasts
plt.figure(figsize=(10, 5.8))
plt.plot(
    dataset_clean["Year"],
    dataset_clean["Monthly_Medical_Reserve"],
    marker="o",
    linewidth=2.2,
    label="Historical data (2011–2024)",
)
plt.plot(
    forecast_years["Year"],
    forecast_years["Predicted_Monthly_Medical_Reserve"],
    marker="o",
    linestyle="--",
    linewidth=2.2,
    label="Linear Regression forecast (2025–2028)",
)
plt.axvline(2024.5, linestyle=":", linewidth=1.5)
plt.title("Monthly Medical Reserve per Person: Historical Data and Forecast")
plt.xlabel("Year")
plt.ylabel("Monthly Medical Reserve (€)")
plt.xticks(range(2011, 2029), rotation=45)
plt.grid(True, linestyle="--", alpha=0.45)
plt.legend()
plt.tight_layout()
plt.savefig(CHART_FILE, dpi=180, bbox_inches="tight")
plt.show()
print("\nChart saved to:", CHART_FILE)
