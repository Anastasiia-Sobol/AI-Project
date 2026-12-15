# Importing Relevant Libraries
import pandas as pd
import streamlit as st # Streamlit is the library which transforms Python Scripts into a user interface which appears like an app, without HTML / CSS code.
import warnings

from sklearn.linear_model import LinearRegression

# Imports libraries that will encode Location and Number of Bedrooms as 0s and 1s
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

# Pipeline connects pre-processing and machine learning components of the code
from sklearn.pipeline import Pipeline

# Importing the Algorithm, ARIMA
from statsmodels.tsa.arima.model import ARIMA

from pathlib import Path

'''
# Configuring the browser tab for the Rental Affordability Calculator
st.set_page_config(
    page_title="Irish Rental Affordability Calculator (2026Q4)",
    # Sets the Favicon
    page_icon="🏠",
    layout="wide",
)
'''

# __file__ is the path of the current Python script, however .resolve() turns it into the full script beginning in C:\Users\... and parent moves this up a step to find the project folder
project_folder = Path(__file__).resolve().parent

@st.cache_resource
def load_rental_engine():

    # Loading the CSV File into an initial Dataframe
    df_property_rental=pd.read_csv(project_folder / "Irish_Rent_Prices_2020_2025.csv")


    #-------------------------------------------------------------------------------------------------------
    # Part 2: Building the Model and Multiples Linear Regression Algorithm (which will be used as a backup)                 
    #-------------------------------------------------------------------------------------------------------

    df_model = df_property_rental.copy()

    # The Number of Bedrooms column will then be filtered to only include 'One Bed', 'Two Bed', 'Three Bed' and 'Four plus bed', eliminating the more vague categories
    bedroom_categories=["One bed", "Two bed", "Three bed", "Four plus bed"]

    # Filters the Number of Bedrooms column in df_model to only include the filtered bedroom types above
    df_model = df_model[
        df_model["Number of Bedrooms"].isin(bedroom_categories)
    ]

    # Filtering to All Property Types. This decision was made to look at the Aggregate Rentals across all Property Types; as the calculator explores what room and price the person wants, not whether it's a detatched / semi-detatched / terraced house or apartment.
    df_model = df_model[
        df_model["Property Type"] == "All property types"
    ]

    # Drops rows where the VALUE column is missing from this filtered 46,816 rows
    df_model = df_model.dropna(subset=["VALUE"])

    # The code below converts the quarters to numerical values by reading their strings and then performing calculations
    df_model["Quarter Number"] = (
        # This keeps only the first 4 characters, e.g. for 2022Q1, it just keeps 2022, and converts it to an integer. 
        # It then subtracts it from the beginning of the data (e.g. 2022-2020=2).
        # Multiplying this by 4 represents that for example, there were 4 quarters in each of the 2 years between 2020-2022.
        (df_model["Quarter"].str[:4].astype(int) - 2020) * 4

        # This section above that calculated "8" for example is then added to the last character of 2022Q1, which is 1, to represent that 2022Q1 is the 9th quarter of the data.
        + df_model["Quarter"].str[-1].astype(int)
    )


    # Defines y, "VALUE" as the target variable that the model will be predicting
    y = df_model["VALUE"]
    # Defines X, "Location", "Number of Bedrooms", and "Quarter Number" as the predictors
    X = df_model[["Location", "Number of Bedrooms", "Quarter Number"]]


    # Defines Location and Number of Bedrooms as categorical values and Quarter Number (previously calculated above) as a numerical value.
    categorical_features = ["Location", "Number of Bedrooms"]
    numerical_features = ["Quarter Number"]

    encoded_categorical_data = ColumnTransformer(
        transformers=[
            # This encodes the Location and Number of Bedrooms categories numerically as 0s and 1s. Handle_Unknown="ignore" means that the programme will not crash when encountering a location not previously encountered in training
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            # This preserves the Quarter Number category in its' form.
            ("num", "passthrough", numerical_features)
        ]
    )

    # Setting Training Data for df_model
    # Tells Python that the Quarter Numbers below 20, which represent 2020Q1-2024Q4 are the training data. These will be marked as True and the remaining marked as False.
    train_mask = df_model["Quarter Number"] <= 20

    # Setting training data for the predictors.
    X_train = X[train_mask]
    y_train = y[train_mask]


    #----------------------------------------------------------------------
    #Algorithm 1: Multiple Linear Regression (This is different from the Linear Regression calculated on time only earlier, as it takes all the predictors X variables into account)
    #----------------------------------------------------------------------

    # Uses Pipeling to combine the encoded categorical data transformed earlier as the Preprocessor and the LinearRegression algorithm as the regressor.
    linear_regression_model = Pipeline([
        ("encoded_categorical_data", encoded_categorical_data),
        ("regressor", LinearRegression())
    ])

    # Trains the model
    linear_regression_model.fit(X_train, y_train)

    return df_model, linear_regression_model



#-----------------------------------------------------------------------------------------------
# Part 3: Making Future Predictions of 2026 Rental Values using Best Accuracy Algoritm: ARIMA                 
#-----------------------------------------------------------------------------------------------

# Creates a function named predict_rent that stores the users' selected location and number of bedrooms.
def predict_rent(location, bedrooms, df_model, linear_regression_model):
    # We are making predictions for the current quarter, 2026Q4, which is 4 quarters ahead of where the data ends (2025Q4)
    steps_ahead=4

    # When this information has been collected, subset finds only the rows containing the exact number of bedrooms and location specified by the user.
    subset = df_model[
        (df_model["Location"] == location) &
        (df_model["Number of Bedrooms"] == bedrooms)
    ].sort_values("Quarter Number")

    # This section will only proceed if this location and Number of Bedrooms pairing appears 24 times (1 time per quarter). There are 446 locations that have this.
    if len(subset) == 24:

        # Extracts the Quarters and defines them as the time-series index
        series = subset["VALUE"].copy()
        series.index = pd.PeriodIndex(subset["Quarter"], freq="Q")

        # Uses the same code to fit the ARIMA model as used above. with warnings is used to ensure the terminal remains clean of warnings.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = ARIMA(series, order=(1, 1, 1), trend="t").fit()

        # Forecasts 4 steps ahead into the future (2026Q1 - 2026Q4) and isolates the last item here (2026Q4) as this is the current prediction that we want.
        forecast = model.forecast(steps=steps_ahead).iloc[-1]
        # Returns the predicted value and labels it as an ARIMA prediction.
        return round(float(forecast), 2), "ARIMA(1,1,1) + Trend (24-quarter history)"

    # If the Number of Bedrooms and Location combination do not have 24 observations (one for each quarter, there are 583 that have this), Multiples Linear Regression is used for the prediction, rather than ARIMA.
    else:
        # 4 steps ahead from the 24th quarter (2025Q4) is the current quarter (2026Q4)
        future_q_num = 24 + steps_ahead
        # Creates a dataframe involving the categories that Multiples Linear Regression expects, Location, Number of Bedrooms and Quarter
        input_df = pd.DataFrame([{
            "Location": location,
            "Number of Bedrooms": bedrooms,
            "Quarter Number": future_q_num
        }])
        # Runs the Linear Regression prediction and prints the output.
        forecast = linear_regression_model.predict(input_df)[0]
        return round(float(forecast), 2), "Multiple Linear Regression (limited history fallback)"




#-----------------------------------------------------------------------------------------------
# Part 4: Developing the Terminal-Based User Input Calculator              
#-----------------------------------------------------------------------------------------------

def make_rental_calculator():
    st.header("🏠 Irish Rental Affordability Calculator (2026Q4)")
    st.write(
        "Forecasts **2026Q4 monthly rent** using RTB Rental Index data (`2020Q1-2025Q4`) "
        "via **ARIMA(1,1,1) with linear trend** (with **Multiple Linear Regression** fallback "
        "for towns with incomplete quarterly history) and evaluates affordability against a "
        "**35% net-income threshold**."
    )

    # Pulls the cached dataset and backup Multiples Linear Regression model
    df_model, linear_regression_model = load_rental_engine()
    # Creates an alphabetical list of all 374 available locations
    available_locations = sorted(df_model["Location"].unique())

    # Defines the following monthly income brackets rather than asking the user to enter their exact monthly amount. The first value in each of the 4 tuples is the label. The 2nd, 3rd and 4th values represent low, medium or high incomes within these brackets.
    brackets = [
        ("Under €2,000", 1500, 1750, 1999),
        ("€2,000 - €2,499", 2000, 2250, 2499),
        ("€2,500 - €2,999", 2500, 2750, 2999),
        ("€3,000 - €3,499", 3000, 3250, 3499),
        ("€3,500 - €4,499", 3500, 4000, 4499),
        ("€4,500 or more", 4500, 5000, 5500),
    ]

    # Maps each text label back to its 4-part tuple to extract the low, medium and high values
    bracket_map = {b[0]: b for b in brackets}

    # Create two side-by-side columns for the user's two inputs
    col1, col2 = st.columns(2)

    # This requires a default value which has been set to Sligo
    with col1:
        # If Sligo was not available, it would go back to the first available location, Abbeyfeale
        default_idx = available_locations.index("Sligo") if "Sligo" in available_locations else 0
        # The selectbox function allows the user to either type to filter by a known location or scroll through a list
        location = st.selectbox(
            "Select a town, city, or county (type to search)",
            options=available_locations,
            index=default_idx,
        )

    with col2:
        bracket_label = st.selectbox(
            "Select Your Monthly Net (Take-Home) Income Range",
            # Extracts just the labels, not each tuple with 3 values
            options=[b[0] for b in brackets],
            # Defaults to €2,500 - €2,999
            index=2,  
        )

    # Unpack the selected tuple to get low_inc, mid_inc, and high_inc
    _, low_inc, mid_inc, high_inc = bracket_map[bracket_label]

    
    # Primary action button — runs the predictions when clicked
    if st.button("Calculate 2026Q4 Affordability", type="primary"):
        st.divider()
        st.subheader(f"2026Q4 Rent Forecast for {location} | Income: {bracket_label}")

        bedroom_options = ["One bed", "Two bed", "Three bed", "Four plus bed"]
        # Creates an empty Dictionary named Forecasts to store the predicted rental values for each Number of Bedrooms category
        forecasts = {}
        # Allows for all dictionary entries to be converted into a DataFrame later, each item in rows becomes a row in the DataFrame
        rows=[]

        # The loop runs for each category in Bedroom options defined above
        for bed in bedroom_options:

            # Calls the predict_rent function defined earlier in Part 3, and specifies the chosen location and Number of Bedrooms category used in this run
            rent, model_used = predict_rent(location, bed, df_model, linear_regression_model)
            # Adds a new value to the forecasts dictionary for each Number of Bedrooms category, storing the rental prection
            forecasts[bed] = rent
            # Calculates the amount of the users' monthly income left over after rent is deducted, using the middle value from the income bracket selected.
            leftover_mid = round(mid_inc - rent, 2)
            # Calculates the percentage of the middle income amount spent on rent.
            share_pct = round((rent / mid_inc) * 100, 1)

            # Labels whether this property size is within the 35% guideline
            affordable_flag = "Yes (less than or equal to 35%)" if (rent / mid_inc) <= 0.35 else "No (greater than 35%)"

            # For each Number of Bedrooms category, a row is created, which saves the following information under columns 
            rows.append({
                "Property Size": bed,
                "Predicted Rent (2026Q4)": f"€{rent:,.2f}/mo",
                "Income Leftover (Midpoint)": f"€{leftover_mid:,.2f}",
                "Share of Net Income": f"{share_pct}%",
                "Within 35% Guideline?": affordable_flag,
                "Forecasting Model": model_used,
            })

        # Displays the 4 rows as a clean table in the browser
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        # Creates a new list called affordable_whole, 
        affordable_whole = []
        # Loops through every pair of Number of Bedrooms and Rental Values in the forecasts dictionary
        for bed, rent in forecasts.items():
            # Tests whether the rent is less than or equal to 35% of the users' income
            if (rent / mid_inc) <= 0.35:
                # If the above is true, the model adds this Number of Bedrooms Category to affordable_whole as a potential option
                affordable_whole.append(bed)
        
        # Displays a green banner if sole tenancy is affordable, or an amber warning otherwise
        if affordable_whole:
            st.success(
                f"**Recommendation: AFFORDABLE SOLE TENANCY** — Within the 35% net-income "
                f"guideline (€{mid_inc:,.2f} midpoint), you can afford: **{', '.join(affordable_whole)}**."
            )
        else:
            st.warning(
                f"**Recommendation: CONSIDER HOUSE SHARING** — All sole tenancies exceed 35% "
                f"of your midpoint net income (€{mid_inc:,.2f})."
            )
        
        
        # Estimate per-room rent for a 3-bed and 4-bed house share by dividing three bed and four plus bed entries by 3 or 4, and keeps 2 decimal places
        share_3bed = round(forecasts["Three bed"] / 3, 2)
        share_4bed = round(forecasts["Four plus bed"] / 4, 2)

        # The notation #### tells the programme to use a small subheading in the browser
        st.markdown("#### Estimated House-Share Room Costs (from Rental Index)")

        # Splits the browser page into two equally spaced columns
        s_col1, s_col2 = st.columns(2)

        with s_col1:
            # st.metric displays three stacked pieces of text in a card
            st.metric(
                label="Room in a 3-Bed Share",
                value=f"€{share_3bed:,.2f}/mo",
                delta=f"{round((share_3bed / mid_inc) * 100, 1)}% of income",
                # Turns off green-red colouring (green when positive, red when negative) because this rental affordability calculator is not associated with losses and gains
                delta_color="off",
            )

        with s_col2:
            st.metric(
                label="Room in a 4-Bed Share",
                value=f"€{share_4bed:,.2f}/mo",
                delta=f"{round((share_4bed / mid_inc) * 100, 1)}% of income",
                delta_color="off",
            )

# Launches the app when run via `streamlit run`
if __name__ == "__main__":
    make_rental_calculator()

