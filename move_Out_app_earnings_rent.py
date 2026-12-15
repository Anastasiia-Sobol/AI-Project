# =========================================================
# AM I READY TO MOVE OUT?
# AI Financial Readiness Assessment Application
# =========================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from pathlib import Path
from Rental_Calculator import load_rental_engine, predict_rent


# ---------------- APPLICATION CONFIGURATION ----------------

st.set_page_config(
    page_title="Am I Ready to Move Out?",
    page_icon="🏠",
    layout="wide"
)

project_folder = Path(__file__).resolve().parent


# ---------------- LOADING DATA AND AI MODELS ----------------

@st.cache_data
def load_data():

    industry_profiles = pd.read_csv(
        project_folder / "Irish_Industry_Profiles.csv"
    )

    employment_outlook = pd.read_csv(
        project_folder / "Irish_Employment_Outlook.csv"
    )

    return industry_profiles, employment_outlook


@st.cache_resource
def load_models():

    clustering_bundle = joblib.load(
        project_folder / "earnings_clustering_model.pkl"
    )

    classification_bundle = joblib.load(
        project_folder / "employment_classification_model.pkl"
    )

    return clustering_bundle, classification_bundle


try:

    industry_profiles, employment_outlook = load_data()

    clustering_bundle, classification_bundle = load_models()

    df_rental_model, rent_linear_regression_model = load_rental_engine()

except Exception as error:

    st.error(f"Unable to load AI system: {error}")

    st.stop()


# ---------------- APPLICATION HEADING ----------------

st.title("🏠 Am I Ready to Move Out?")

st.subheader(
    "AI-Powered Financial Readiness Assessment"
)

st.write(
    "Explore your financial position using personal "
    "financial information, Irish rental and economic "
    "data, and trained machine learning models."
)

st.divider()


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.header("About the Application")

    st.write(
        "This application combines personal financial "
        "assessments with machine learning analysis of "
        "Irish rental prices, earnings and employment "
        "data."
    )

    st.header("AI System Status")

    st.success("K-Means model loaded")

    st.success("Random Forest model loaded")

    st.success("ARIMA & MLR rent engine loaded")

    st.success("Industry profiles loaded")

    st.success("Employment forecasts loaded")

    st.header("Data Source")

    st.write(
        "Central Statistics Office (CSO): "
        "Earnings, Hours and Employment data."
    )

    st.write(
        "Residential Tenancies Board (RTB): "
        "Irish Rent Prices (2020-2025)"
    )

    st.header("Model Information")

    st.write("Clustering: K-Means")

    st.write("Classification: Random Forest")

    st.write(
        "Rent Forecasting: ARIMA(1,1,1) "
        "and Multiples Linear Regression"
    )

    st.write("Forecast horizon: Four quarters")

    st.warning(
        "This application is an educational prototype, "
        "not professional financial advice."
    )


# ---------------- APPLICATION TABS ----------------

assessment_tab, industry_tab, model_tab = st.tabs(
    [
        "Financial Assessment",
        "Industry Insights",
        "AI Models and Methodology"
    ]
)


# ---------------- FINANCIAL ASSESSMENT ----------------

with assessment_tab:

    st.header("Your Financial Information")

    st.write(
        "Enter your current financial circumstances "
        "and anticipated living expenses."
    )

    # --- 2026Q4 RTB Rent Lookup: Calculates the Optimum Rental Situation based on the Location Chosen & Income, whether this is a House Share or a Sole Property Rental ---
    rent_col1, rent_col2 = st.columns(2)
    available_locations = sorted(df_rental_model["Location"].unique())
    default_location_idx = available_locations.index("Sligo") if "Sligo" in available_locations else 0

    with rent_col1:
        selected_location = st.selectbox(
            "Target location (2026Q4 RTB forecast)",
            options=available_locations,
            index=default_location_idx,
        )

    with rent_col2:
        monthly_income = st.number_input(
            "Monthly take-home income (€)",
            min_value=0.0,
            value=2300.0,
            step=50.0,
        )

    # Forecast all 4 property sizes for the selected location
    bedroom_types = ["One bed", "Two bed", "Three bed", "Four plus bed"]
    forecasts = {}
    for b_type in bedroom_types:
        rent_val, model_used = predict_rent(
            selected_location, b_type, df_rental_model, rent_linear_regression_model
        )
        forecasts[b_type] = (rent_val, model_used)

    max_affordable_rent = monthly_income * 0.35
    one_bed_rent, one_bed_model = forecasts["One bed"]


    # Check sole tenancy from largest to smallest within the 35% budget
    affordable_sole = [
        (b_type, float(rent_val), model_used)
        # Loops through the four bedroom sizes in order from largest (which is considered the best option if you can afford it), to smallest.
        for b_type in ["Four plus bed", "Three bed", "Two bed", "One bed"]

        # Unpacks the rent value and the model used (ARIMA or Multiples Linear Regression depending on data availability) from the forecasts dictionary
        for rent_val, model_used in [forecasts[b_type]]

        # Only keeps the rent values that fall under the users' 35% rent income limit
        if rent_val <= max_affordable_rent
    ]

    # This only continues if there is something in affordable_sole, if not it progresses to house share estimates below
    if affordable_sole:

        # Takes the first option from affordable_sole where there is multiple, if someone can afford both a 1-bed and a 2-bed property, it takes the 2-bed first
        best_sole_type, recommended_rent, best_sole_model = affordable_sole[0]
        recommendation_label = f"Sole Tenancy ({best_sole_type}) — €{recommended_rent:,.2f}/mo"
        st.success(
            f"**Recommended Option ({selected_location}):** {recommendation_label}\n\n"
            f"Fits within your 35% affordability limit of **€{max_affordable_rent:,.2f}/mo**\n\n"
            f"*Forecast Model: {best_sole_model}*"
        )
    else:
        # Looks for the Number of Bedrooms exact category from the dictionary, /2, /3 and /4 splits the rent value by the Number of Bedrooms. 
        # Each item in this tuple is numbered, Two bed is the best option [1], followed by three bed and then four bed
        share_options = [
            ("Two bed (per room)", "Two bed", forecasts["Two bed"][0] / 2),
            ("Three bed (per room)", "Three bed", forecasts["Three bed"][0] / 3),
            ("Four plus bed (per room)", "Four plus bed", forecasts["Four plus bed"][0] / 4),
        ]

        # Pick the most comfortable share (fewest housemates) within 35%, else cheapest
        affordable_shares = [opt for opt in share_options if opt[2] <= max_affordable_rent]
        best_share_name, best_b_key, best_rent_val = (
            affordable_shares[0] if affordable_shares else min(share_options, key=lambda x: x[2])
        )

        best_share_model = forecasts[best_b_key][1]
        recommended_rent = float(best_rent_val)
        recommendation_label = f"House Share ({best_share_name}) — €{recommended_rent:,.2f}/mo"

        if recommended_rent <= max_affordable_rent:
            st.info(
                f"**Recommended Option ({selected_location}):** {recommendation_label}\n\n"
                f"Sole tenancy (€{one_bed_rent:,.2f}/mo) exceeds your 35% limit of **€{max_affordable_rent:,.2f}/mo**\n\n"
                f"*Forecast Model: {best_share_model}*"
            )
        else:
            st.warning(
                f"**Recommended Option ({selected_location}):** {recommendation_label}\n\n"
                f"Most affordable option, though still above your 35% limit of **€{max_affordable_rent:,.2f}/mo**\n\n"
                f"*Forecast Model: {best_share_model}*"
            )

    with st.form("financial_assessment"):

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Income and Savings")

            current_savings = st.number_input(
                "Current savings (€)",
                min_value=0.0,
                value=4500.0,
                step=100.0
            )

            sector = st.selectbox(
                "Employment sector",
                sorted(
                    industry_profiles["Sector"]
                    .dropna().unique()
                )
            )

            employment_status = st.selectbox(
                "Employment status",
                [
                    "Permanent full-time",
                    "Permanent part-time",
                    "Temporary contract",
                    "Self-employed",
                    "Other"
                ]
            )

            monthly_debt = st.number_input(
                "Monthly debt repayments (€)",
                min_value=0.0,
                value=0.0,
                step=25.0
            )

        with col2:

            st.subheader("Expected Living Expenses")

            monthly_rent = st.number_input(
                "Expected monthly rent (€)",
                min_value=0.0,
                value=float(recommended_rent),
                step=50.0
            )

            utilities = st.number_input(
                "Monthly utilities (€)",
                min_value=0.0,
                value=150.0,
                step=25.0
            )

            groceries = st.number_input(
                "Monthly groceries (€)",
                min_value=0.0,
                value=300.0,
                step=25.0
            )

            transport = st.number_input(
                "Monthly transport (€)",
                min_value=0.0,
                value=150.0,
                step=25.0
            )

            other_expenses = st.number_input(
                "Other monthly expenses (€)",
                min_value=0.0,
                value=200.0,
                step=25.0
            )

        st.subheader("Moving Costs and Savings Goals")

        col3, col4 = st.columns(2)

        with col3:

            deposit = st.number_input(
                "Expected rental deposit (€)",
                min_value=0.0,
                value=float(recommended_rent),
                step=50.0
            )

            moving_costs = st.number_input(
                "Other initial moving costs (€)",
                min_value=0.0,
                value=500.0,
                step=50.0
            )

        with col4:

            emergency_target = st.number_input(
                "Desired emergency fund (months)",
                min_value=0,
                max_value=24,
                value=3
            )

            monthly_savings_target = st.number_input(
                "Desired monthly savings (€)",
                min_value=0.0,
                value=200.0,
                step=25.0
            )

        analyse = st.form_submit_button(
            "Analyse My Financial Readiness",
            use_container_width=True
        )


    # ---------------- FINANCIAL CALCULATIONS ----------------

    if analyse:

        total_expenses = (
            monthly_rent
            + utilities
            + groceries
            + transport
            + other_expenses
            + monthly_debt
        )

        monthly_balance = (
            monthly_income - total_expenses
        )

        initial_costs = (
            deposit + moving_costs
        )

        remaining_savings = (
            current_savings - initial_costs
        )

        required_emergency_fund = (
            total_expenses * emergency_target
        )

        total_savings_required = (
            initial_costs + required_emergency_fund
        )

        savings_shortfall = max(
            0,
            total_savings_required - current_savings
        )

        if monthly_income > 0:

            rent_percentage = (
                monthly_rent / monthly_income
            ) * 100

        else:

            rent_percentage = None

        if total_expenses > 0:

            emergency_coverage = (
                max(0, remaining_savings)
                / total_expenses
            )

        else:

            emergency_coverage = None


        # ---------------- FINANCIAL RESULTS ----------------

        st.divider()

        st.header("Your Financial Assessment")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Monthly Income",
            f"€{monthly_income:,.2f}"
        )

        col2.metric(
            "Monthly Expenses",
            f"€{total_expenses:,.2f}"
        )

        col3.metric(
            "Monthly Balance",
            f"€{monthly_balance:,.2f}"
        )

        col4.metric(
            "Remaining Savings",
            f"€{remaining_savings:,.2f}"
        )

        col5, col6, col7, col8 = st.columns(4)

        col5.metric(
            "Income Spent on Rent",
            f"{rent_percentage:.1f}%"
            if rent_percentage is not None
            else "N/A"
        )

        col6.metric(
            "Emergency Fund Coverage",
            f"{emergency_coverage:.1f} months"
            if emergency_coverage is not None
            else "N/A"
        )

        col7.metric(
            "Total Savings Target",
            f"€{total_savings_required:,.2f}"
        )

        col8.metric(
            "Savings Shortfall",
            f"€{savings_shortfall:,.2f}"
        )


        # ---------------- READINESS ASSESSMENT ----------------

        st.subheader("Financial Readiness Indicators")

        if monthly_income <= 0 or monthly_rent <= 0:

            st.warning(
                "Please provide a positive income "
                "and expected rental cost for a "
                "meaningful assessment."
            )

        elif monthly_balance <= 0:

            st.error(
                "Your current budget does not provide "
                "a positive monthly surplus."
            )

        elif current_savings < initial_costs:

            st.error(
                "Your current savings do not cover "
                "your anticipated initial moving costs."
            )

        elif remaining_savings < required_emergency_fund:

            st.warning(
                "Your monthly budget is positive, "
                "but your savings do not yet meet "
                "your chosen emergency fund target."
            )

        elif monthly_balance < monthly_savings_target:

            st.warning(
                "Your expenses are covered, but your "
                "monthly savings target is not met."
            )

        else:

            st.success(
                "Your entered budget meets your selected "
                "savings and emergency fund targets."
            )

        st.caption(
            "This assessment uses transparent financial "
            "rules and your selected savings targets. "
            "It is not a machine-learned readiness score."
        )


        # ---------------- EXPENDITURE CHART ----------------

        st.subheader("Monthly Expenditure Breakdown")

        expense_data = pd.DataFrame({

            "Category": [
                "Rent",
                "Utilities",
                "Groceries",
                "Transport",
                "Other Expenses",
                "Debt Repayments"
            ],

            "Monthly Cost": [
                monthly_rent,
                utilities,
                groceries,
                transport,
                other_expenses,
                monthly_debt
            ]

        })

        # Improved monthly expenditure chart

        fig, ax = plt.subplots(figsize=(10, 5))

        bars = ax.barh(
            expense_data["Category"],
            expense_data["Monthly Cost"],
            color="steelblue"
        )

        ax.bar_label(
            bars,
            fmt="€%.2f",
            padding=5
        )

        ax.set_title("Monthly Expenditure Breakdown")
        ax.set_xlabel("Monthly Expenditure (€)")
        ax.set_xlim(
            0,
            max(expense_data["Monthly Cost"].max() * 1.25, 1)
        )

        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.3)

        fig.tight_layout()

        st.pyplot(fig)

        plt.close(fig)

        # ---------------- PERSONALISED RECOMMENDATIONS ----------------

        st.subheader("Personalised Recommendations")

        if monthly_balance < 0:

            st.write(
                f"• Reduce monthly expenditure or "
                f"increase income by more than "
                f"€{abs(monthly_balance):,.2f} "
                f"to achieve a positive budget."
            )

        if savings_shortfall > 0:

            st.write(
                f"• An additional "
                f"€{savings_shortfall:,.2f} "
                f"is required to meet your selected "
                f"moving and emergency savings targets."
            )

        if monthly_balance < monthly_savings_target:

            st.write(
                f"• Your monthly savings target exceeds "
                f"your available monthly balance by "
                f"€{monthly_savings_target - monthly_balance:,.2f}."
            )

        if employment_status in [
            "Temporary contract",
            "Self-employed",
            "Other"
        ]:

            st.write(
                "• Consider how changes in income "
                "could affect your monthly budget."
            )

        st.write(
            "• Confirm actual rental costs and include "
            "all recurring and irregular expenditure "
            "before making a decision."
        )


        # ---------------- SENSITIVITY ANALYSIS ----------------

        st.subheader("What If Your Circumstances Change?")

        scenario_data = pd.DataFrame({

            "Scenario": [
                "Current Budget",
                "Income decreases by 10%",
                "Rent increases by 10%",
                "Other expenses increase by 10%",
                "Income and rent change together"
            ],

            "Monthly Balance (€)": [

                monthly_balance,

                monthly_income * 0.90
                - total_expenses,

                monthly_income
                - total_expenses
                - monthly_rent * 0.10,

                monthly_income
                - total_expenses
                - (total_expenses - monthly_rent
                   - monthly_debt) * 0.10,

                monthly_income * 0.90
                - total_expenses
                - monthly_rent * 0.10
            ]
        })

        st.dataframe(
            scenario_data.round(2),
            use_container_width=True,
            hide_index=True
        )

        # Improved sensitivity analysis chart

        fig, ax = plt.subplots(figsize=(11, 5))

        scenario_colours = [
            "seagreen" if value >= 0 else "indianred"
            for value in scenario_data["Monthly Balance (€)"]
        ]

        bars = ax.barh(
            scenario_data["Scenario"],
            scenario_data["Monthly Balance (€)"],
            color=scenario_colours
        )

        ax.bar_label(
            bars,
            fmt="€%.2f",
            padding=5
        )

        ax.axvline(
            0,
            color="black",
            linewidth=1
        )

        ax.set_title("Financial Sensitivity Analysis")
        ax.set_xlabel("Monthly Balance (€)")
        ax.invert_yaxis()
        ax.margins(x=0.25)
        ax.grid(axis="x", alpha=0.3)

        fig.tight_layout()

        st.pyplot(fig)

        plt.close(fig)
        
        st.caption(
            "The 10% changes are illustrative stress-test "
            "assumptions, not economic forecasts."
        )


        # ---------------- PERSONALISED AI INDUSTRY INSIGHT ----------------

        st.subheader("AI Industry Analysis")

        selected_profile = industry_profiles[
            industry_profiles["Sector"] == sector
        ]

        selected_outlook = employment_outlook[
            employment_outlook["Sector"] == sector
        ]

        st.write(f"Employment sector: **{sector}**")

        if not selected_profile.empty:

            try:

                cluster_features = (
                    clustering_bundle["features"]
                )

                X_industry = selected_profile[
                    cluster_features
                ]

                scaled_industry = (
                    clustering_bundle["scaler"]
                    .transform(X_industry)
                )

                predicted_cluster = (
                    clustering_bundle["model"]
                    .predict(scaled_industry)[0]
                )

                st.metric(
                    "K-Means Industry Cluster",
                    int(predicted_cluster)
                )
                
                # Explain the industry cluster characteristics

                cluster_descriptions = {

                    0: (
                        "Industries generally characterised by higher "
                        "earnings and longer working hours."
                    ),

                    1: (
                        "Industries generally characterised by lower "
                        "earnings and shorter working hours."
                    ),

                    2: (
                        "Industries characterised by greater historical "
                        "economic volatility."
                    )
                }

                st.info(
                    cluster_descriptions.get(
                        int(predicted_cluster),
                        "Industry profile unavailable."
                    )
                )

                st.caption(
                    "These descriptions are based on historical "
                    "industry characteristics from 2023 to 2025. "
                    "They are not individual financial risk ratings."
                )

                st.caption(
                    "Cluster numbers identify groups "
                    "of economically similar industries. "
                    "They are not financial risk ratings."
                )

            except Exception as error:

                st.warning(
                    f"Clustering prediction unavailable: "
                    f"{error}"
                )

        if not selected_outlook.empty:

            st.write(
                "**Experimental employment outlook**"
            )

            st.dataframe(
                selected_outlook[
                    [
                        "Forecast_Quarter",
                        "Employment_Outlook",
                        "Estimated_Growth_Probability"
                    ]
                ].round(2),
                hide_index=True,
                use_container_width=True
            )

            st.warning(
                "Employment forecasts refer to the "
                "economic sector, not your personal "
                "employment security."
            )


# ---------------- INDUSTRY INSIGHTS TAB ----------------

with industry_tab:

    st.header("Irish Economic Industry Insights")

    st.write(
        "Explore historical industry characteristics "
        "and experimental machine learning predictions."
    )

    selected_sector = st.selectbox(
        "Select an industry to investigate",
        sorted(
            industry_profiles["Sector"]
            .dropna().unique()
        ),
        key="industry_selection"
    )

    profile = industry_profiles[
        industry_profiles["Sector"] == selected_sector
    ]

    outlook = employment_outlook[
        employment_outlook["Sector"] == selected_sector
    ]

    st.subheader("Historical Industry Profile")

    st.dataframe(
        profile.T,
        use_container_width=True
    )

    st.subheader("Experimental Employment Forecast")

    st.dataframe(
        outlook.T,
        use_container_width=True
    )

    st.subheader("Comparison of Economic Sectors")

    if "Estimated_Growth_Probability" in employment_outlook:

        chart_data = employment_outlook[
            [
                "Sector",
                "Estimated_Growth_Probability"
            ]
        ].set_index("Sector")

        st.bar_chart(chart_data)

    st.warning(
        "These forecasts are experimental. "
        "The model-estimated probabilities have not "
        "been calibrated and should not be treated "
        "as reliable probabilities of future outcomes."
    )


# ---------------- MODEL METHODOLOGY TAB ----------------

with model_tab:

    st.header("Machine Learning Models")

    st.write(
        "Multiple supervised and unsupervised "
        "machine learning techniques were investigated "
        "during the development of this application."
    )

    methodology = pd.DataFrame({

        "Technique": [
            "Linear Regression",
            "Artificial Neural Network",
            "K-Means Clustering",
            "Decision Tree",
            "Random Forest",
            "ARIMA(1,1,1) Time Series",
            "Multiple Linear Regression"
        ],

        "Purpose": [
            "Earnings forecasting",
            "Alternative earnings forecasting",
            "Economic industry segmentation",
            "Employment growth classification",
            "Ensemble employment classification",
            "Primary quarterly rent forecasting (24-quarter history)",
            "Fallback rent forecasting (limited history locations)"
        ],

        "Learning Type": [
            "Supervised",
            "Supervised",
            "Unsupervised",
            "Supervised",
            "Supervised",
            "Supervised (Time Series)",
            "Supervised"
        ]

    })

    st.dataframe(
        methodology,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Random Forest Model Information")

    st.write(
        "Saved model:",
        type(classification_bundle["model"]).__name__
    )

    st.write(
        "Best hyperparameters:",
        classification_bundle.get("best_parameters")
    )

    validation_score = classification_bundle.get(
        "validation_balanced_accuracy"
    )

    if validation_score is not None:

        st.metric(
            "Validation Balanced Accuracy",
            f"{validation_score * 100:.1f}%"
        )

    st.subheader("Classification Model Evaluation")

    comparison_path = (
        project_folder
        / "Classification_Model_Comparison.csv"
    )

    if comparison_path.exists():

        comparison = pd.read_csv(comparison_path)

        st.dataframe(
            comparison.round(3),
            use_container_width=True,
            hide_index=True
        )

        st.bar_chart(
            comparison.set_index("Model")[
                [
                    "Accuracy",
                    "Balanced_Accuracy",
                    "Macro_F1"
                ]
            ]
        )

    st.subheader("Rental Affordability Classification Evaluation")
    st.write(
        "In order to evaluate the accuracy levels of the Rent "
        "Forecasting Engine, which combines the ARIMA (1,1,1) "
        "and Multiples Linear Regression algorithms, predictions "
        "of the 2025Q1-2025Q4 Test data were classified against "
        "the 35%-of-income rent affordability threshold based on "
        "an estimated monthly income of €2,300."
    )

    r_col1, r_col2, r_col3, r_col4 = st.columns(4)
    r_col1.metric("Accuracy", "98.57%")
    r_col2.metric("Recall", "93.02%")
    r_col3.metric("Precision", "60.61%")
    r_col4.metric("F1 Score", "0.7339")

    rent_classification_report = pd.DataFrame({
        "Class": ["Unaffordable (>35%)", "Affordable (<=35%)"],
        "Precision": [1.00, 0.61],
        "Recall": [0.99, 0.93],
        "F1-Score": [0.99, 0.73],
        "Support (2025 Test)": [1991, 43]
    })

    st.dataframe(
        rent_classification_report,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("**Confusion Matrix (2025 Test Set — €805/mo Threshold)**")

    cm_image_path = project_folder / "Figure_1.png"
    if cm_image_path.exists():
        left_col, _ = st.columns([2, 1])
        with left_col:
            st.image(
                str(cm_image_path),
                caption="35% Affordability Decision Confusion Matrix (Hybrid ARIMA + MLR)",
                width="stretch"
            )
    else:
        png_files = [f.name for f in project_folder.glob("*.png")]
        st.warning(f"Image not found. PNG files in folder: {png_files}")



    st.subheader("Model Limitations and Guardrails")

    st.markdown("""
    - Economic forecasts are experimental.
    - Sector averages do not represent individual salaries.
    - Employment growth does not guarantee job security.
    - Personal financial calculations use user-entered values.
    - Industry clusters are not financial risk classifications.
    - The application does not make binding financial decisions.
    - Human judgement remains necessary.
    - No personal financial information is written to a file
      by this application code.
    """)

    st.info(
        "The application is a hybrid decision-support "
        "system combining trained machine learning models "
        "with transparent financial calculations."
    )
    
    # =========================================================
# LIVE RANDOM FOREST PREDICTION ENGINE
# =========================================================

@st.cache_data
def prepare_live_features():

    raw_data = pd.read_csv(
        project_folder /
        "Earnings_Hours_Labour_Employment.csv"
    )

    # Match the statistics used during model training

    statistics = {
        "Employment": "Employment",

        "Average Weekly Earnings":
            "Weekly_Earnings",

        "Average Hourly Earnings":
            "Hourly_Earnings",

        "Average Weekly Paid Hours":
            "Weekly_Hours",

        "Average Hourly Earnings excluding Irregular Earnings":
            "Regular_Hourly_Earnings",

        "Average weekly earnings excluding irregular and overtime earnings":
            "Regular_Weekly_Earnings"
    }

    # Filter the original dataset

    live_data = raw_data[
        (raw_data["Type of Employee"] == "All employees")
        &
        (raw_data["Statistic Label"].isin(statistics))
        &
        (raw_data["Economic Sector NACE Rev 2"].isin(
            industry_profiles["Sector"]
        ))
    ].copy()

    live_data["VALUE"] = pd.to_numeric(
        live_data["VALUE"],
        errors="coerce"
    )

    # Transform the dataset into wide format

    live_wide = live_data.pivot(
        index=[
            "Economic Sector NACE Rev 2",
            "Quarter"
        ],
        columns="Statistic Label",
        values="VALUE"
    ).reset_index()

    live_wide = live_wide.rename(
        columns=statistics
    )

    live_wide = live_wide.rename(
        columns={
            "Economic Sector NACE Rev 2": "Sector"
        }
    )

    live_wide["Quarter"] = pd.PeriodIndex(
        live_wide["Quarter"],
        freq="Q"
    )

    live_wide = live_wide.sort_values(
        ["Sector", "Quarter"]
    ).reset_index(drop=True)

    # Recreate the original engineered features

    live_wide["Quarterly_Employment_Growth"] = (
        live_wide.groupby("Sector")["Employment"]
        .pct_change(1) * 100
    )

    live_wide["Annual_Employment_Growth"] = (
        live_wide.groupby("Sector")["Employment"]
        .pct_change(4) * 100
    )

    live_wide["Annual_Earnings_Growth"] = (
        live_wide.groupby("Sector")["Weekly_Earnings"]
        .pct_change(4) * 100
    )

    live_wide["Annual_Hours_Growth"] = (
        live_wide.groupby("Sector")["Weekly_Hours"]
        .pct_change(4) * 100
    )

    live_wide["Employment_Volatility"] = (
        live_wide.groupby("Sector")[
            "Quarterly_Employment_Growth"
        ].transform(
            lambda x: x.rolling(4).std()
        )
    )

    live_wide["Additional_Earnings_Percentage"] = (
        (
            live_wide["Weekly_Earnings"]
            - live_wide["Regular_Weekly_Earnings"]
        )
        / live_wide["Weekly_Earnings"]
    ) * 100

    live_wide["Quarter_Number"] = (
        live_wide["Quarter"].dt.quarter
    )

    return live_wide


# ---------------- LIVE AI PREDICTION INTERFACE ----------------

with industry_tab:

    st.divider()

    st.header("Live AI Employment Prediction")

    st.write(
        "Generate an employment prediction directly "
        "from the trained Random Forest model."
    )

    live_sector = st.selectbox(
        "Select an economic sector",
        sorted(
            industry_profiles["Sector"]
            .dropna().unique()
        ),
        key="live_sector"
    )

    if st.button(
        "Generate Live AI Prediction",
        use_container_width=True
    ):

        try:

            with st.spinner(
                "Processing economic data..."
            ):

                live_features = prepare_live_features()

                latest_quarter = (
                    live_features["Quarter"].max()
                )

                latest_sector_data = live_features[
                    (live_features["Sector"] == live_sector)
                    &
                    (live_features["Quarter"] == latest_quarter)
                ].copy()

                if len(latest_sector_data) != 1:

                    raise ValueError(
                        "Expected one latest-quarter "
                        "observation for this sector."
                    )

                # Retrieve the trained Random Forest

                trained_forest = (
                    classification_bundle["model"]
                )

                required_features = (
                    classification_bundle["features"]
                )

                X_live = latest_sector_data[
                    required_features
                ]

                # Check that all model inputs are valid

                if not np.isfinite(
                    X_live.to_numpy(dtype=float)
                ).all():

                    raise ValueError(
                        "Missing or invalid economic features."
                    )

                # Generate a live prediction

                live_prediction = trained_forest.predict(
                    X_live
                )[0]

                live_probabilities = (
                    trained_forest.predict_proba(X_live)[0]
                )

                class_labels = list(
                    trained_forest.classes_
                )

                growth_probability = (
                    live_probabilities[
                        class_labels.index(1)
                    ] * 100
                )

                no_growth_probability = (
                    live_probabilities[
                        class_labels.index(0)
                    ] * 100
                )

                forecast_quarter = (
                    latest_quarter
                    + classification_bundle.get(
                        "forecast_horizon_quarters", 4
                    )
                )

            # Display prediction results

            st.success(
                "Live machine learning prediction completed."
            )

            st.write(
                f"**Economic sector:** {live_sector}"
            )

            col1, col2 = st.columns(2)

            col1.metric(
                "Economic Data Quarter",
                str(latest_quarter)
            )

            col2.metric(
                "Forecast Quarter",
                str(forecast_quarter)
            )

            col3, col4 = st.columns(2)

            col3.metric(
                "Growth Model Estimate",
                f"{growth_probability:.1f}%"
            )

            col4.metric(
                "No-Growth Model Estimate",
                f"{no_growth_probability:.1f}%"
            )

            if live_prediction == 1:

                st.info(
                    "Model classification: "
                    "Employment Growth"
                )

            else:

                st.info(
                    "Model classification: "
                    "No Employment Growth"
                )

            # Display the model input features

            with st.expander(
                "View Economic Data Used by the AI"
            ):

                st.dataframe(
                    X_live.T.round(3),
                    use_container_width=True
                )

            # Display feature importance

            live_importance = pd.DataFrame({

                "Economic Feature": required_features,

                "Importance":
                    trained_forest.feature_importances_

            }).sort_values(
                "Importance",
                ascending=False
            )

            with st.expander(
                "View AI Feature Importance"
            ):

                st.dataframe(
                    live_importance.round(3),
                    hide_index=True,
                    use_container_width=True
                )

            st.warning(
                "This is an experimental sector-level "
                "employment prediction. Model probability "
                "estimates are uncalibrated and must not "
                "be interpreted as personal job security."
            )

            st.caption(
                "The tuned Random Forest identified "
                "approximately 95% of growth observations "
                "but only 24% of no-growth observations "
                "during testing."
            )

        except Exception as error:

            st.error(
                f"Live prediction could not be generated: "
                f"{error}"
            )
            
            