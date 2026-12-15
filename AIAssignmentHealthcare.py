from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ==============================================================================
# CONFIGURATION & FILE LOADER (.XLSX & .CSV)
# ==============================================================================
POPULATION = 5_100_000
TARGET_YEARS = [2025, 2026, 2027, 2028]
REQUIRED_COLUMN = "Type of Financing Scheme"

def read_table(filepath: Path, nrows=None) -> pd.DataFrame:
    """Read either an Excel (.xlsx/.xls) or CSV dataset cleanly."""
    if filepath.suffix.lower() in [".xlsx", ".xls"]:
        return pd.read_excel(filepath, nrows=nrows)
    return pd.read_csv(filepath, nrows=nrows)

def is_valid_raw_sha09(filepath: Path) -> bool:
    """Verify that a file is a raw CSO SHA09 dataset and not a generated forecast output."""
    lower_name = filepath.name.lower()
    if any(skip in lower_name for skip in ["forecast", "output", "clean", "result"]):
        return False
    try:
        cols = [str(c).strip() for c in read_table(filepath, nrows=1).columns]
        return REQUIRED_COLUMN in cols
    except Exception:
        return False

def find_healthcare_dataset() -> Path:
    """Locate healthcare expenditure.xlsx or SHA09.csv across common project folders."""
    script_dir = Path(__file__).resolve().parent
    home_dir = Path.home()

    search_dirs = [
        script_dir,
        Path.cwd(),
        home_dir / "Downloads",
        home_dir / "Desktop",
        home_dir / "Documents",
        home_dir / "OneDrive - Atlantic TU" / "2026-2027 year3" / "semseter 1" / "artificial inteligence",
    ]
    patterns = ["*.xlsx", "*.xls", "*.csv"]

    for folder in search_dirs:
        if folder.exists():
            for pattern in patterns:
                for fpath in sorted(folder.glob(pattern)):
                    if is_valid_raw_sha09(fpath):
                        return fpath

    for base_dir in [home_dir / "OneDrive - Atlantic TU", home_dir / "Downloads"]:
        if base_dir.exists():
            for pattern in patterns:
                for fpath in sorted(base_dir.rglob(pattern)):
                    if is_valid_raw_sha09(fpath):
                        return fpath

    raise FileNotFoundError(
        f"Could not find 'healthcare expenditure.xlsx' or 'SHA09.csv' containing '{REQUIRED_COLUMN}'.\n"
        f"Please place the CSO SHA09 file into: {script_dir}"
    )

# ==============================================================================
# PART 1: EXPLORATORY DATA ANALYSIS, CLEANING & FEATURE ENGINEERING
# ==============================================================================
def load_and_explore_data(filepath: Path, population: int = POPULATION) -> pd.DataFrame:
    """Audit raw CSO SHA09 table, filter household out-of-pocket costs, and engineer features."""
    print(f"Loading raw CSO dataset from: {filepath}")
    raw_df = read_table(filepath)
    raw_df.columns = [str(col).strip() for col in raw_df.columns]

    print("\n=== PART 1: EXPLORATORY DATA ANALYSIS (RAW DATASET) ===")
    print(f"Raw dataset shape    : {raw_df.shape}")
    print(f"Duplicate rows       : {raw_df.duplicated().sum()}")
    print(f"Missing VALUE entries: {raw_df['VALUE'].isna().sum()} / {len(raw_df)}")

    # Filter strictly for Household Out-of-Pocket Payments (HF.3) across all revenues
    filtered_df = raw_df[
        raw_df["Type of Financing Scheme"].str.contains(
            "Household Out-of-Pocket Payments", na=False
        )
        & (raw_df["Revenue of Financing Scheme"] == "All Revenues (FS.1 - FS.6)")
    ].copy()

    clean_df = (
        filtered_df[["Year", "VALUE"]]
        .dropna()
        .sort_values("Year")
        .reset_index(drop=True)
    )
    clean_df["Year"] = pd.to_numeric(clean_df["Year"], errors="raise").astype(int)
    clean_df["VALUE"] = pd.to_numeric(clean_df["VALUE"], errors="raise")

    # Convert annual national expenditure (EUR millions) to monthly per-person reserve
    clean_df["Monthly_Medical_Reserve"] = (
        clean_df["VALUE"] * 1_000_000 / population
    ) / 12.0

    # Time-series engineered features
    clean_df["YoY_Change_EUR"] = clean_df["Monthly_Medical_Reserve"].diff()
    clean_df["YoY_Growth_Pct"] = clean_df["Monthly_Medical_Reserve"].pct_change() * 100
    clean_df["Lag_1"] = clean_df["Monthly_Medical_Reserve"].shift(1)
    clean_df["Rolling_Mean_2"] = (
        clean_df["Monthly_Medical_Reserve"].shift(1).rolling(2).mean()
    )

    stats = clean_df["Monthly_Medical_Reserve"].agg(["mean", "std", "min", "max"])
    corr_val = clean_df[["Year", "Monthly_Medical_Reserve"]].corr().iloc[0, 1]

    print(f"Filtered shape       : {filtered_df.shape}")
    print(f"Cleaned shape        : {clean_df[['Year', 'VALUE', 'Monthly_Medical_Reserve']].shape}")
    print(f"Observation window   : {clean_df['Year'].min()}-{clean_df['Year'].max()}")
    print(f"Mean Monthly Reserve : EUR {stats['mean']:.2f} (StdDev: EUR {stats['std']:.2f})")
    print(
        f"Min / Max Reserve    : EUR {stats['min']:.2f} ({clean_df.loc[clean_df['Monthly_Medical_Reserve'].idxmin(), 'Year']}) "
        f"to EUR {stats['max']:.2f} ({clean_df.loc[clean_df['Monthly_Medical_Reserve'].idxmax(), 'Year']})"
    )
    print(f"Pearson Correlation (Year vs. Monthly Reserve): r = {corr_val:.4f}")

    return clean_df

# ==============================================================================
# PART 2: CHRONOLOGICAL TRAIN/TEST EVALUATION & MODEL BENCHMARKING
# ==============================================================================
def evaluate_models(df: pd.DataFrame) -> pd.DataFrame:
    """Evaluate OLS Linear Regression, Polynomial (Degree 2), and Lag models on 80/20 split."""
    X = df[["Year"]]
    y = df["Monthly_Medical_Reserve"]

    # Unshuffled chronological split (Train: 2011-2021 [11 yrs] | Test: 2022-2024 [3 yrs])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    # Model 1: Baseline OLS Linear Regression
    ols_eval = LinearRegression().fit(X_train, y_train)
    ols_train_pred = ols_eval.predict(X_train)
    ols_test_pred = ols_eval.predict(X_test)

    # Model 2: Polynomial Regression (Degree 2)
    poly_eval = make_pipeline(PolynomialFeatures(degree=2), LinearRegression())
    poly_eval.fit(X_train, y_train)
    poly_train_pred = poly_eval.predict(X_train)
    poly_test_pred = poly_eval.predict(X_test)

    # Model 3: Autoregressive Lag Model (Lag_1 + Rolling_Mean_2)
    lag_df = df.dropna(subset=["Lag_1", "Rolling_Mean_2"]).copy()
    X_lag = lag_df[["Year", "Lag_1", "Rolling_Mean_2"]]
    y_lag = lag_df["Monthly_Medical_Reserve"]
    X_lag_train, X_lag_test = X_lag.iloc[:-3], X_lag.iloc[-3:]
    y_lag_train, y_lag_test = y_lag.iloc[:-3], y_lag.iloc[-3:]

    lag_eval = LinearRegression().fit(X_lag_train, y_lag_train)
    lag_train_pred = lag_eval.predict(X_lag_train)
    lag_test_pred = lag_eval.predict(X_lag_test)

    comparison = pd.DataFrame([
        {
            "Model": "Baseline OLS Linear Regression",
            "Train_MAE (EUR)": round(mean_absolute_error(y_train, ols_train_pred), 2),
            "Test_MAE (EUR)": round(mean_absolute_error(y_test, ols_test_pred), 2),
            "Test_RMSE (EUR)": round(np.sqrt(mean_squared_error(y_test, ols_test_pred)), 2),
            "Test_R2": round(r2_score(y_test, ols_test_pred), 2),
        },
        {
            "Model": "Enhanced Polynomial (Degree 2)",
            "Train_MAE (EUR)": round(mean_absolute_error(y_train, poly_train_pred), 2),
            "Test_MAE (EUR)": round(mean_absolute_error(y_test, poly_test_pred), 2),
            "Test_RMSE (EUR)": round(np.sqrt(mean_squared_error(y_test, poly_test_pred)), 2),
            "Test_R2": round(r2_score(y_test, poly_test_pred), 2),
        },
        {
            "Model": "Autoregressive Lag (Lag_1 + Roll_2)",
            "Train_MAE (EUR)": round(mean_absolute_error(y_lag_train, lag_train_pred), 2),
            "Test_MAE (EUR)": round(mean_absolute_error(y_lag_test, lag_test_pred), 2),
            "Test_RMSE (EUR)": round(np.sqrt(mean_squared_error(y_lag_test, lag_test_pred)), 2),
            "Test_R2": round(r2_score(y_lag_test, lag_test_pred), 2),
        },
    ])

    print("\n=== PART 2: CHRONOLOGICAL HOLDOUT EVALUATION (Train: 2011-2021 | Test: 2022-2024) ===")
    print(f"Training years: {len(X_train)} | Testing years: {len(X_test)}")
    print(comparison.to_string(index=False))

    return comparison

# ==============================================================================
# PART 3: FULL-HISTORY REFIT, MODEL EXPORT (.CSV & .PKL) & PREDICTION HELPER
# ==============================================================================
def train_and_forecast(
    df: pd.DataFrame,
    future_years: list = TARGET_YEARS,
    output_dir: Path | None = None,
) -> tuple[LinearRegression, pd.DataFrame]:
    """Refit OLS on all 14 observed years (2011-2024), save CSV & PKL artifacts, and forecast."""
    X_full = df[["Year"]]
    y_full = df["Monthly_Medical_Reserve"]

    final_ols = LinearRegression().fit(X_full, y_full)
    slope = float(final_ols.coef_[0])
    intercept = float(final_ols.intercept_)

    final_poly = make_pipeline(PolynomialFeatures(degree=2), LinearRegression()).fit(X_full, y_full)

    future_df = pd.DataFrame({"Year": future_years})
    future_df["OLS_Predicted_Reserve (EUR)"] = final_ols.predict(future_df[["Year"]])
    future_df["Poly_Sensitivity_Reserve (EUR)"] = final_poly.predict(future_df[["Year"]])

    # 95% Prediction Interval (df = 12, two-tailed t_crit = 2.179)
    n = len(X_full)
    x_vals = X_full["Year"].values
    x_mean = np.mean(x_vals)
    sxx = np.sum((x_vals - x_mean) ** 2)
    residuals = y_full.values - final_ols.predict(X_full)
    s_err = np.sqrt(np.sum(residuals ** 2) / (n - 2))
    t_crit = 2.179

    future_x = future_df["Year"].values
    pred_se = s_err * np.sqrt(1 + (1 / n) + ((future_x - x_mean) ** 2) / sxx)
    future_df["Lower_95_CI (EUR)"] = future_df["OLS_Predicted_Reserve (EUR)"] - t_crit * pred_se
    future_df["Upper_95_CI (EUR)"] = future_df["OLS_Predicted_Reserve (EUR)"] + t_crit * pred_se

    print("\n=== PART 3: FINAL MODEL PARAMETERS & 2025-2028 FORECASTS ===")
    print(f"OLS Equation       : Reserve = {slope:.4f} * Year + ({intercept:.2f})")
    print(f"Annual Slope       : +EUR {slope:.2f} / month added each year")
    print(f"In-Sample R2 (Full): {r2_score(y_full, final_ols.predict(X_full)):.4f}")
    print("\nExploratory Forecasts (not official CSO observations):")
    print(future_df.round(2).to_string(index=False))

    if output_dir is not None:
        output_csv = output_dir / "SHA09_forecast_output.csv"
        future_df.round(2).to_csv(output_csv, index=False)

        # Export .pkl model bundle to match team Streamlit architecture (moveOut_app.py)
        model_bundle = {
            "model": final_ols,
            "features": ["Year"],
            "population_assumption": POPULATION,
            "forecast_table": future_df.round(2),
        }
        output_pkl = output_dir / "healthcare_expenditure_model.pkl"
        joblib.dump(model_bundle, output_pkl)
        print(f"\nSaved forecast CSV to : {output_csv}")
        print(f"Saved model bundle to : {output_pkl}")

    return final_ols, future_df

def predict_healthcare(
    model: LinearRegression,
    target_year: int = 2026,
    household_size: int = 1,
) -> tuple[float, str]:
    """Reusable prediction helper (analogous to predict_rent) for app integration."""
    input_df = pd.DataFrame([{"Year": int(target_year)}])
    per_person = float(model.predict(input_df)[0])
    total_reserve = round(per_person * household_size, 2)
    return total_reserve, f"OLS Linear Regression ({target_year}, {household_size} person(s))"

# ==============================================================================
# PART 4: VISUALISATION & TERMINAL HEALTHCARE AFFORDABILITY CALCULATOR
# ==============================================================================
def plot_results(df: pd.DataFrame, forecast_df: pd.DataFrame, output_dir: Path) -> None:
    """Generate two-panel forecast + YoY inflation chart and save to disk."""
    chart_path = output_dir / "SHA09_medical_reserve_forecast_enhanced.png"
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10.5, 8.2), gridspec_kw={"height_ratios": [2.2, 1]}
    )

    ax1.plot(
        df["Year"],
        df["Monthly_Medical_Reserve"],
        marker="o",
        color="#1B365D",
        linewidth=2.4,
        label="Historical CSO Data (2011-2024)",
    )
    ax1.plot(
        forecast_df["Year"],
        forecast_df["OLS_Predicted_Reserve (EUR)"],
        marker="o",
        linestyle="--",
        color="#D97706",
        linewidth=2.4,
        label="Baseline OLS Forecast (2025-2028)",
    )
    ax1.plot(
        forecast_df["Year"],
        forecast_df["Poly_Sensitivity_Reserve (EUR)"],
        marker="s",
        linestyle="-.",
        color="#0F6B78",
        linewidth=1.8,
        alpha=0.85,
        label="Polynomial Sensitivity Trend (Degree 2)",
    )
    ax1.fill_between(
        forecast_df["Year"],
        forecast_df["Lower_95_CI (EUR)"],
        forecast_df["Upper_95_CI (EUR)"],
        color="#F59E0B",
        alpha=0.18,
        label="95% Prediction Interval (OLS)",
    )

    last_actual = df.iloc[-1]
    ax1.annotate(
        f"2024 Actual: EUR {last_actual['Monthly_Medical_Reserve']:.2f}",
        xy=(last_actual["Year"], last_actual["Monthly_Medical_Reserve"]),
        xytext=(2020.8, 64.5),
        arrowprops=dict(arrowstyle="->", color="#1B365D", lw=1.1),
        fontsize=9.5,
        fontweight="bold",
        color="#1B365D",
    )
    est_2026 = forecast_df[forecast_df["Year"] == 2026].iloc[0]
    ax1.annotate(
        f"2026 Baseline: EUR {est_2026['OLS_Predicted_Reserve (EUR)']:.2f}/mo",
        xy=(2026, est_2026["OLS_Predicted_Reserve (EUR)"]),
        xytext=(2025.2, 54.0),
        arrowprops=dict(arrowstyle="->", color="#B45309", lw=1.1),
        fontsize=9.5,
        fontweight="bold",
        color="#B45309",
    )

    ax1.axvline(2024.5, linestyle=":", color="#64748B", linewidth=1.5)
    ax1.set_title(
        "Monthly Out-of-Pocket Medical Reserve per Person in Ireland (2011-2028)",
        fontsize=12.5,
        fontweight="bold",
        color="#1B365D",
    )
    ax1.set_ylabel("Monthly Reserve (EUR)", fontsize=10.5)
    ax1.set_xticks(range(2011, 2029))
    ax1.tick_params(axis="x", rotation=45)
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(loc="upper left", fontsize=9)

    yoy_df = df.dropna(subset=["YoY_Change_EUR"])
    bar_colors = [
        "#DC2626" if val >= 2.5 else "#0F6B78" if val >= 0 else "#64748B"
        for val in yoy_df["YoY_Change_EUR"]
    ]
    ax2.bar(yoy_df["Year"], yoy_df["YoY_Change_EUR"], color=bar_colors, width=0.65)
    ax2.axhline(0, color="#334155", linewidth=1)
    ax2.set_title(
        "Year-over-Year Change in Monthly Medical Reserve (Red = Post-2020 Inflation Surge >= EUR 2.50/mo)",
        fontsize=10.5,
        fontweight="bold",
        color="#1B365D",
    )
    ax2.set_xlabel("Year", fontsize=10.5)
    ax2.set_ylabel("YoY Change (EUR)", fontsize=10.5)
    ax2.set_xticks(range(2012, 2025))
    ax2.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(chart_path, dpi=200, bbox_inches="tight")
    plt.show()
    print(f"Enhanced two-panel chart saved to: {chart_path}")

def get_income_bracket():
    """Shared monthly take-home income brackets aligned with the team rental calculator."""
    brackets = [
        ("Under EUR 2,000", 1500, 1750, 1999),
        ("EUR 2,000 - EUR 2,499", 2000, 2250, 2499),
        ("EUR 2,500 - EUR 2,999", 2500, 2750, 2999),
        ("EUR 3,000 - EUR 3,499", 3000, 3250, 3499),
        ("EUR 3,500 - EUR 4,499", 3500, 4000, 4499),
        ("EUR 4,500 or more", 4500, 5000, 5500),
    ]
    print("\nSelect Your Monthly Net (Take-Home) Income Range:")
    for i, (label, _, _, _) in enumerate(brackets, start=1):
        print(f"  {i}. {label}")

    while True:
        choice = input("Enter choice (1-6, or press Enter for default 3): ").strip()
        if choice == "":
            return brackets[2]
        if choice in ["1", "2", "3", "4", "5", "6"]:
            return brackets[int(choice) - 1]
        print("Please enter a number from 1 to 6.")

def run_healthcare_calculator(model: LinearRegression) -> None:
    """Terminal-based healthcare affordability calculator matching team rent calculator style."""
    print("\n" + "=" * 62)
    print("   IRISH HEALTHCARE RESERVE CALCULATOR (2026-2028)")
    print("=" * 62)

    bracket_label, low_inc, mid_inc, high_inc = get_income_bracket()

    while True:
        hh_input = input("Enter household size (1-6, or press Enter for 1): ").strip()
        if hh_input == "":
            household_size = 1
            break
        if hh_input.isdigit() and 1 <= int(hh_input) <= 6:
            household_size = int(hh_input)
            break
        print("Please enter a valid number between 1 and 6.")

    print(f"\nHealthcare Reserve Forecast | Income: {bracket_label} | Household: {household_size}")
    print("-" * 62)

    for yr in [2026, 2027, 2028]:
        reserve, _ = predict_healthcare(model, target_year=yr, household_size=household_size)
        share_pct = round((reserve / mid_inc) * 100, 2)
        status = "OK (<= 3.0%)" if share_pct <= 3.0 else "HIGH (> 3.0%)"
        print(
            f"  Year {yr} | Reserve: EUR {reserve:>6,.2f}/mo | "
            f"Share of mid income: {share_pct:>4.2f}% [{status}]"
        )

    print("-" * 62)
    reserve_2026, _ = predict_healthcare(model, target_year=2026, household_size=household_size)
    if (reserve_2026 / mid_inc) <= 0.03:
        print("Recommendation: AFFORDABLE MEDICAL BUFFER")
        print("  Projected healthcare costs stay within the 3.0% net-income guideline.")
    else:
        print("Recommendation: BUDGET EXTRA CONTINGENCY")
        print("  Household medical reserve exceeds 3.0% of your midpoint net income.")
    print("=" * 62)

# ==============================================================================
# MAIN EXECUTION PIPELINE
# ==============================================================================
if __name__ == "__main__":
    script_folder = Path(__file__).resolve().parent
    dataset_path = find_healthcare_dataset()

    dataset_clean = load_and_explore_data(dataset_path, POPULATION)
    eval_comparison = evaluate_models(dataset_clean)
    final_ols_model, forecast_table = train_and_forecast(
        dataset_clean, TARGET_YEARS, script_folder
    )

    plot_results(dataset_clean, forecast_table, script_folder)
    run_healthcare_calculator(final_ols_model)
