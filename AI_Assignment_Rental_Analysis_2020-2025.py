# Importing Relevant Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Loading the CSV File into an initial Dataframe
df_property_rental=pd.read_csv("Irish_Rent_Prices_2020_2025.csv")
print(df_property_rental.head())
print(df_property_rental.columns)


#--------------------------------------------
# Part 1: Exploratory Data Analysis               
#--------------------------------------------

print(df_property_rental.shape)
print(df_property_rental.describe())
print("\nInformation about the Dataset:")
print(df_property_rental.info())
print("\nChecking for duplicate rows:")
print(df_property_rental.duplicated().sum())


# Analysis of Missing Values, which are all found in the VALUE Column
print("\nDisplaying the number of blank values, i.e. NaN values present:")
print(df_property_rental.isna().sum())
missingValues=df_property_rental['VALUE'].isna().sum()
availableValues=df_property_rental['VALUE'].notna().sum()

plt.pie([availableValues, missingValues], labels=['Available','Missing'], autopct='%1.1f%%')
plt.title("Comparison of Missing and Available Values in the VALUE column")
plt.show()

# Statistical analysis of the VALUE column
print("\nStatistical Information about the VALUE column:")
print(df_property_rental['VALUE'].describe())

# Shows how many categories belong to the Number of Bedrooms Column
print("\nDisplaying the frequency of each value in a column:")
print(df_property_rental['Number of Bedrooms'].value_counts())



# Analysis of the distribution of missing values in the VALUE column across other categories
print("\nInvestigating whether the missing values in the VALUE column are evenly distributed by Number of Rooms")
print(df_property_rental['VALUE'].isna().groupby(df_property_rental['Number of Bedrooms']).value_counts())

print("\nInvestigating whether the missing values in the VALUE column are evenly distributed by Location")
print(df_property_rental['VALUE'].isna().groupby(df_property_rental['Location']).value_counts())

print("\nInvestigating whether the missing values in the VALUE column are evenly distributed by Property Type")
print(df_property_rental['VALUE'].isna().groupby(df_property_rental['Property Type']).value_counts())


print("\nInvestigating whether the missing values in the VALUE column are evenly distributed by Quarter")
print(df_property_rental['VALUE'].isna().groupby(df_property_rental['Quarter']).value_counts())

missingbyQuarter=df_property_rental['VALUE'].isna().groupby(df_property_rental['Quarter']).sum()
availablebyQuarter=df_property_rental['VALUE'].notna().groupby(df_property_rental['Quarter']).sum()

print(missingbyQuarter)
print(availablebyQuarter)

df_rental_quarterly=pd.concat([missingbyQuarter, availablebyQuarter], axis=1)
df_rental_quarterly.columns=["Missing Values", "Available Values"]
print(df_rental_quarterly)
print(df_rental_quarterly.shape)

print(df_rental_quarterly.index)
plt.bar(df_rental_quarterly.index, df_rental_quarterly['Missing Values'], label='Missing Values')
plt.bar(
    df_rental_quarterly.index,
    df_rental_quarterly['Available Values'],
    bottom=df_rental_quarterly['Missing Values'],
    label='Available Values'
)
plt.legend()
plt.title('Missing and Available Rental Values by Quarter')
plt.xticks(rotation=90)
plt.show()



# Creating an analysing a new dataframe with missing values dropped
df_property_rental_full=df_property_rental.dropna(subset=['VALUE'])

print("\nFollowing creation of the dataframe with missing values eliminated, this reveals the structure of the new dataframe")
print(df_property_rental_full.shape)
print(df_property_rental_full['VALUE'].isna().sum())
print(df_property_rental.shape)


# Examination of availabilility of data for the most up-to-date quarter, 2025Q4, by All Property Types
print("\nInvestigating the availability of the most recent data, 2025 Q4, by All Property Types")
print(
    df_property_rental[
        (df_property_rental['Quarter'] == '2025Q4') &
        (df_property_rental['Property Type'] == 'All property types')
    ]['VALUE'].isna().value_counts()
)

# Filtering this data
df_rental_2025q4=df_property_rental_full[
    (df_property_rental_full['Quarter']=='2025Q4') &
    (df_property_rental_full['Property Type'] == 'All property types')
]
print(df_rental_2025q4.shape)


# Creating a new filtered version of df_rental_2025q4 that will explore 2025 Q4 Rental Data by Location
print("\nInvestigation of 2025 Q4 Rental Data by Location")
df_rental_location_2025q4=df_rental_2025q4[
    (df_rental_2025q4['Number of Bedrooms'] == 'All bedrooms') &
    (df_rental_2025q4['Property Type'] == 'All property types')
]
print(df_rental_location_2025q4.shape)

rent_by_location=df_rental_location_2025q4.groupby('Location')['VALUE'].mean()
print(rent_by_location)

print(f"Highest average monthly rent, found in {rent_by_location.idxmax()} was {rent_by_location.max()}")
print(f"Lowest average monthly rent, found in {rent_by_location.idxmin()} was {rent_by_location.min()}")

top10=rent_by_location.nlargest(10)
bottom10=rent_by_location.nsmallest(10)

plt.bar(top10.index, top10)
plt.xlabel("Location")
plt.ylabel("Average Monthly Rent (€)")
plt.title("10 Most Expensive Rental Locations in Ireland (2025 Q4)")
plt.xticks(rotation=15)
plt.show()

plt.bar(bottom10.index, bottom10)
plt.xlabel("Location")
plt.ylabel("Average Monthly Rent (€)")
plt.title("10 Least Expensive Rental Locations in Ireland (2025 Q4)")
plt.xticks(rotation=15)
plt.show()



# Analysing how rent has changed over time, filtering VALUE on All Bedrooms and All Property Types    
df_rental_over_time=df_property_rental_full[
    (df_property_rental_full['Number of Bedrooms'] == 'All bedrooms') &
    (df_property_rental_full['Property Type'] == 'All property types')
]
print(df_rental_over_time.shape)
quarterly_rent = df_rental_over_time.groupby('Quarter')['VALUE'].mean()
print(quarterly_rent)

# Uses the reset_index function on the Quarterly Rent variable, as Quarter is the index of this variable
df_quarterly_rent = quarterly_rent.reset_index()
print(df_quarterly_rent.head())

df_quarterly_rent['Quarter Number']=list(range(1,25))
print(df_quarterly_rent)


print("\n\nCounting how many times each quarter appears:")
print(df_quarterly_rent['Quarter'].value_counts().sort_index())


print("\nCalculates the correlation between time and rent amount (filtered by All Bedroom types and All Property types)")
print(df_quarterly_rent.corr(numeric_only=True)["VALUE"].abs().sort_values(ascending=False))

# Displays this on a scatter plot
plt.scatter(df_quarterly_rent["Quarter Number"], df_quarterly_rent["VALUE"])
plt.xlabel("Quarter")
plt.ylabel("Average Monthly Rent (€)")
plt.title("Correlation Between Time and Average Rent")
plt.show()

# Displays this on a line plot with markers
plt.plot(df_quarterly_rent["Quarter Number"], df_quarterly_rent["VALUE"], marker="o")
plt.xlabel("Quarter")
plt.ylabel("Average Monthly Rent (€)")
plt.title("Average Monthly Rent Over Time")
plt.show()




#--------------------------------------------
# Part 2: Building the Model                 
#--------------------------------------------

# Part 2: Section 1: Linear Regression

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Imports libraries that will encode Location and Number of Bedrooms as 0s and 1s
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

# Pipeline connects pre-processing and machine learning components of the code
from sklearn.pipeline import Pipeline

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# Importing the next Algorithm, Decision Tree Regression
from sklearn.tree import DecisionTreeRegressor

# Importing the next Algorithm, Random Forest Tree Regression
from sklearn.ensemble import RandomForestRegressor

# Importing the next Algorithm, Exponential Smoothing
from statsmodels.tsa.holtwinters import ExponentialSmoothing

# Importing the final Algorithm, ARIMA
from statsmodels.tsa.arima.model import ARIMA


import warnings
from statsmodels.tools.sm_exceptions import ConvergenceWarning



# Creates two-dimensional series (X) as Quarter Number, and one-dimensional series (y) as VALUE
X = df_quarterly_rent[["Quarter Number"]]
y = df_quarterly_rent["VALUE"]

print("\nSplitting Data into Training Data (2020-2024) and Testing Data (2025)")
X_train = X.iloc[0:20]
X_test = X.iloc[20:]

y_train = y.iloc[0:20]
y_test = y.iloc[20:]

print(X_train.shape)
print(X_test.shape)
print(y_train.shape)
print(y_test.shape)

print("\nThe shape of X (two-dimensional variable) and y (one-dimensional variable)")
print(X.shape)
print(y.shape)

model=LinearRegression()
model.fit(X_train,y_train)

print("\nTesting what the model has learned: ")
print("Intercept:", model.intercept_)
print("Slope:", model.coef_)

predictions = model.predict(X_test)

print("Predicted Rental Values:")
print(predictions)

actual_rent=plt.scatter(X_test, y_test, label="Actual Rental Values")
predicted_rent=plt.plot(X_test, predictions, label="Predicted Rental Values")
plt.title("Combined Scatter Plot and Line Plot to show Real and Predicted values on the Test Data (2025Q1-2025Q4 Only)")
plt.legend()
plt.show()

plt.scatter(X, y, label="Actual Rental Values")
plt.plot(X, model.predict(X), label="Predicted Rental Values")
plt.title("Combined Scatter Plot and Line Plot to show Real Rental Values and Predicted Rental Values")
plt.legend()
plt.show()



# Part 2 Section 2: Further Modelling

print("\nMaking a copy of the original df_property_rental to use with the model")
df_model = df_property_rental.copy()
print(df_model.head())
print(df_model.shape)

print("\nLists the unique entries in the Number of Bedrooms column")
print(df_model["Number of Bedrooms"].unique())

# The Number of Bedrooms column will then be filtered to only include 'One Bed', 'Two Bed', 'Three Bed' and 'Four plus bed', eliminating the more vague categories
bedroom_categories=["One bed", "Two bed", "Three bed", "Four plus bed"]

# Filters the Number of Bedrooms column in df_model to only include the filtered bedroom types above
df_model = df_model[
    df_model["Number of Bedrooms"].isin(bedroom_categories)
]

print("\nDisplaying the information about the new, filtered df_model with the selected Bedroom types")
print(df_model["Number of Bedrooms"].value_counts())
print(df_model.shape)

# Filtering to All Property Types. This decision was made to look at the Aggregate Rentals across all Property Types; as the calculator explores what room and price the person wants, not whether it's a detatched / semi-detatched / terraced house or apartment.
df_model = df_model[
    df_model["Property Type"] == "All property types"
]

print("\nDisplaying information about df_model with new filters")
print(df_model["Property Type"].value_counts())
print(df_model.shape)

# Drops rows where the VALUE column is missing from this filtered 46,816 rows
df_model = df_model.dropna(subset=["VALUE"])

print("\nChecking the information left following removal of missing values:")
print(df_model.shape)
print(df_model["VALUE"].isna().sum())

print("Following the filtering out of Missing Values, checks how many usable values remain per Number of Bedrooms category")
print(df_model["Number of Bedrooms"].value_counts())

# The code below converts the quarters to numerical values by reading their strings and then performing calculations
df_model["Quarter Number"] = (
    # This keeps only the first 4 characters, e.g. for 2022Q1, it just keeps 2022, and converts it to an integer. 
    # It then subtracts it from the beginning of the data (e.g. 2022-2020=2).
    # Multiplying this by 4 represents that for example, there were 4 quarters in each of the 2 years between 2020-2022.
    (df_model["Quarter"].str[:4].astype(int) - 2020) * 4

    # This section above that calculated "8" for example is then added to the last character of 2022Q1, which is 1, to represent that 2022Q1 is the 9th quarter of the data.
    + df_model["Quarter"].str[-1].astype(int)
)

print("\nPrints the newly calculated Quarter Numbers, drops any duplicate values and sorts the quarter numbers in order from 1-24")
print(df_model[["Quarter", "Quarter Number"]].drop_duplicates().sort_values("Quarter Number"))


# Defines y, "VALUE" as the target variable that the model will be predicting
y = df_model["VALUE"]
# Defines X, "Location", "Number of Bedrooms", and "Quarter Number" as the predictors
X = df_model[["Location", "Number of Bedrooms", "Quarter Number"]]

print("\nDisplays the dimensions of these new X and y variables")
print(X.shape)
print(y.shape)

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

# Setting Training and Testing Data for df_model

# Tells Python that the Quarter Numbers below 20, which represent 2020Q1-2024Q4 are the training data. These will be marked as True and the remaining marked as False.
train_mask = df_model["Quarter Number"] <= 20

# Setting training and testing data for the predictors and the target (VALUE). The ~ represents NOT.
X_train = X[train_mask]
X_test = X[~train_mask]

y_train = y[train_mask]
y_test = y[~train_mask]

print("\nTesting that these training and testing groups have been created correctly:")
print(X_train.shape, X_test.shape)
print(y_train.shape, y_test.shape)



#----------------------------------------------------------------------
#Algorithm 1: Multiple Linear Regression (This is different from the Linear Regression calculated on time only earlier, as it takes all the predictors X variables into account)
#----------------------------------------------------------------------

# Uses Pipeline to combine the encoded categorical data transformed earlier as the Preprocessor and the LinearRegression algorithm as the regressor.
linear_regression_model = Pipeline([
    ("encoded_categorical_data", encoded_categorical_data),
    ("regressor", LinearRegression())
])

# Trains the model
linear_regression_model.fit(X_train, y_train)

print("\nPrints the intercept and coefficients learned")
# named_steps["regressor"] is used to identify the regressor (algorithmic) part of the formula above
print("Intercept:", linear_regression_model.named_steps["regressor"].intercept_)
print("Coefficients:", linear_regression_model.named_steps["regressor"].coef_)

predictions = linear_regression_model.predict(X_test)
print("\nPredicted Rental Values:")
print(predictions[:20])

# Creates a scatter plot showing the real values, saved in y_test and the predicted values
plt.scatter(y_test, predictions)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color="red", linestyle="--", label="Perfect Predictions")
plt.legend()
plt.xlabel("Actual Rental Prices (€)")
plt.ylabel("Predicted Rental Prices (€)")
plt.title("Actual vs Predicted Rental Prices - Linear Regression")
plt.show()

print("\nErrors of the Predictions")
meanAbsoluteError = mean_absolute_error(y_test, predictions)
print("Mean Absolute Error:", meanAbsoluteError)

rootmeanSquaredError = mean_squared_error(y_test, predictions) ** 0.5
print("Root Mean Squared Error:", rootmeanSquaredError)

rSquared = r2_score(y_test, predictions)
print("R-squared:", rSquared)


#----------------------------------------------------------------------
#Algorithm 2: Decision Tree Regression
#----------------------------------------------------------------------

# Uses Pipeling to combine the encoded categorical data transformed earlier as the Preprocessor and the RandomForestRegressor algorithm as the regressor.
decision_tree_model = Pipeline([
    ("encoded_categorical_data", encoded_categorical_data),
    # random_state=42 below ensures that the results are reproducible when re-running the model's random processes
    ("regressor", DecisionTreeRegressor(random_state=42))
])

decision_tree_model.fit(X_train, y_train)

decision_tree_predictions = decision_tree_model.predict(X_test)

print("Decision Tree Predicted Rental Values:")
print(decision_tree_predictions[:20])

print("\nErrors of the Decision Tree Predictions")
meanAbsoluteError_decisionTree = mean_absolute_error(y_test, decision_tree_predictions)
print("Mean Absolute Error:", meanAbsoluteError_decisionTree)

rootmeanSquaredError_decisionTree = mean_squared_error(y_test, decision_tree_predictions) ** 0.5
print("Root Mean Squared Error:", rootmeanSquaredError_decisionTree)

rSquared_decisionTree = r2_score(y_test, decision_tree_predictions)
print("R-squared:", rSquared_decisionTree)



#----------------------------------------------------------------------
#Algorithm 3: Random Forest Tree Regression
#----------------------------------------------------------------------

# Uses Pipeling to combine the encoded categorical data transformed earlier as the Preprocessor and the RandomForestRegressor algorithm as the regressor.
random_forest_model = Pipeline([
    ("encoded_categorical_data", encoded_categorical_data),
    # random_state=42 below ensures that the results are reproducible when re-running the model's random processes
    ("regressor", RandomForestRegressor(random_state=42))
])

random_forest_model.fit(X_train, y_train)

random_forest_predictions = random_forest_model.predict(X_test)

print("Random Forest Predicted Rental Values:")
print(random_forest_predictions[:20])

print("\nErrors of the Random Forest Tree Predictions")
meanAbsoluteError_Forest = mean_absolute_error(y_test, random_forest_predictions)
print("Mean Absolute Error:", meanAbsoluteError_Forest)

rootmeanSquaredError_Forest = mean_squared_error(y_test, random_forest_predictions) ** 0.5
print("Root Mean Squared Error:", rootmeanSquaredError_Forest)

rSquared_Forest = r2_score(y_test, random_forest_predictions)
print("R-squared:", rSquared_Forest)



#----------------------------------------------------------------------
#Algorithm 4: Exponential Smoothing
#----------------------------------------------------------------------

print("\nChecks available rows before proceeding:")
print(df_model[[
    "Location",
    "Number of Bedrooms",
    "Quarter",
    "Quarter Number",
    "VALUE"
]].head())

print(df_model["Number of Bedrooms"].unique())

# Using the location of Sligo and the Number of Bedrooms category of Two bed to begin
sligo_two_bed = df_model[
    (df_model["Location"] == "Sligo") &
    (df_model["Number of Bedrooms"] == "Two bed")
]

print("\nInformation available about rows which have a location of Sligo, Sligo and the Number of Bedrooms of Two bed")
print(sligo_two_bed[["Quarter", "Quarter Number", "VALUE"]])
print("\nNumber of observations:", len(sligo_two_bed))

print(
    df_model[
        df_model["Location"].str.contains("Sligo", case=False)
    ]["Location"].unique()
)

print("\nPrints the rows that meet the criteria Sligo and Two bed, sorted by Quarter Number")
print(sligo_two_bed[["Quarter", "Quarter Number", "VALUE"]].sort_values("Quarter Number"))

sligo_two_bed = sligo_two_bed.sort_values("Quarter Number")

exponential_training_test = sligo_two_bed["VALUE"].iloc[:20]
exponential_testing_test = sligo_two_bed["VALUE"].iloc[20:]

print("Training observations:", len(exponential_training_test))
print("Testing observations:", len(exponential_testing_test))

exponential_training_test = exponential_training_test.reset_index(drop=True)

exponential_training_test.index = pd.period_range(
    start="2020Q1",
    periods=len(exponential_training_test),
    freq="Q"
)

# Trains the exponential smoothing model using the Training and Testing data from above
exponential_model_test = ExponentialSmoothing(
    exponential_training_test,
    trend="add",
    seasonal=None
).fit()

# Predicts the first four quarters of 2025 using Exponential Smoothing
exponential_predictions_test = exponential_model_test.forecast(steps=4)

print("Exponential Smoothing Forecast:")
print(exponential_predictions_test)


print("\nErrors of the Exponential Smoothing Forecast")

meanAbsoluteError_ExponentialTest = mean_absolute_error(
    exponential_testing_test, exponential_predictions_test
)
print("Mean Absolute Error:", meanAbsoluteError_ExponentialTest)

rootmeanSquaredError_ExponentialTest = mean_squared_error(
    exponential_testing_test, exponential_predictions_test
) ** 0.5
print("Root Mean Squared Error:", rootmeanSquaredError_ExponentialTest)

rSquared_ExponentialTest = r2_score(
    exponential_testing_test, exponential_predictions_test
)
print("R-squared:", rSquared_ExponentialTest)


# Now that the test on Sligo and Two bed is complete, the model will use a loop to carry out predictions for every combination of Location and Number of Bedrooms existing in the filtered data
location_bedroom_combinations = df_model[
    ["Location", "Number of Bedrooms"]
].drop_duplicates()

print("Total location-bedroom combinations:",
    len(location_bedroom_combinations))

print("\nBedroom categories:")
print(df_model["Number of Bedrooms"].unique())

print("\nNumber of locations:",
    df_model["Location"].nunique())

# It has been found that there are 374 available locations. The following code checks their availability by quarter.
quarter_counts = df_model.groupby(
    ["Location", "Number of Bedrooms"]
)["Quarter"].nunique()

print("Total combinations:", len(quarter_counts))
print("Combinations with 24 quarters:", (quarter_counts == 24).sum())
print("Combinations with fewer than 24 quarters:", (quarter_counts < 24).sum())

# Creates a list to collect the results for the model
exponential_results = []
failed_combinations = 0

# This 'for' loop goes through each individual Location and Bedroom combination in the data. 
for location, bedroom in location_bedroom_combinations.values:
    # combination_data extracts the values from each of these combinations
    combination_data = df_model[
        (df_model["Location"] == location) &
        (df_model["Number of Bedrooms"] == bedroom)
    # The data is sorted chronologically by Quarter
    ].sort_values("Quarter Number")

    # If the combined data isn't available across all 24 quarters, it is dropped. The model is just working with the 446 available.
    if len(combination_data) != 24:
        continue
    
    # Splits this combined data into training and testing subsets.
    exponential_training_data = combination_data["VALUE"].iloc[:20]
    exponential_testing_data = combination_data["VALUE"].iloc[20:]

    # Sets the quarters of 2020Q1 - 2024Q4 as the index for the training data.
    exponential_training_data.index = pd.PeriodIndex(
        combination_data["Quarter"].iloc[:20],
        freq="Q"
    )

    # Try means that the model will attempt to execute this training of the Exponential Smoothing model for all combinations, regardless of whether some of the combinnations are unsuccessful.
    try:
        exponential_model = ExponentialSmoothing(
            exponential_training_data,
            trend="add",
            seasonal=None
        ).fit()

        exponential_predictions = exponential_model.forecast(steps=4)

        #Errors of the Exponential Smoothing predictions
        meanaverageError_Exponential = mean_absolute_error(exponential_testing_data, exponential_predictions)

        rootmeanSquaredError_Exponential = mean_squared_error(exponential_testing_data, exponential_predictions) ** 0.5

        r_squared_Exponential = r2_score(exponential_testing_data, exponential_predictions)

        exponential_results.append({
            "Location": location,
            "Bedrooms": bedroom,
            "Mean Average Error": meanaverageError_Exponential,
            "Root Mean Squared Error": rootmeanSquaredError_Exponential,
            "R-squared": r_squared_Exponential
        })
    
    # If a combination fails, the counter increases and the loop continues.
    except Exception as error:
        print(f"Failed: {location}, {bedroom}")
        print(f"Error type: {type(error).__name__}")
        print(f"Error details: {error}")
        break

print("Successful models:", len(exponential_results))
print("Failed models:", failed_combinations)

# Converts the results from the for loop into a new DataFrame, df_exponential_results
df_exponential_results = pd.DataFrame(exponential_results)
print(df_exponential_results.head())

# As there are 446 results, this summarises the Mean Average Error, Root Mean Squared Error and R-Squared calculations by getting their averages
print(df_exponential_results[
    ["Mean Average Error", "Root Mean Squared Error", "R-squared"]
].mean())

# Shows statistical information about the R-squared calculations
print(df_exponential_results["R-squared"].describe())

positive_r_squared = (
    df_exponential_results["R-squared"] > 0
).sum()

print("Positive R-squared:", positive_r_squared)
print("Negative or zero R-squared:", 446 - positive_r_squared)


#----------------------------------------------------------------------
#Algorithm 5: ARIMA
#----------------------------------------------------------------------

# In a similar way to Exponential Smoothing, we will begin with testing just on one location and one number of bedrooms category first, reusing sligo_two_bed

arima_training_test = sligo_two_bed["VALUE"].iloc[:20]
arima_testing_test = sligo_two_bed["VALUE"].iloc[20:]

# Sets the index as the quarters beginning in 2020Q1
arima_training_test = arima_training_test.reset_index(drop=True)
arima_training_test.index = pd.period_range(
    start="2020Q1",
    periods=len(arima_training_test),
    freq="Q"
)

arima_model_test = ARIMA(
    arima_training_test,

#    The Three 1's in Arima represent the following:
#            First 1: P: Uses a previous observation to make the next
#            Second 1: D: Differences the data once to make the series more stationary
#            Third 1: Q: Uses a forecast error in the model

    order=(1, 1, 1)
).fit()

# Generates predictions for the testing data (2025Q1 - 2025Q4)
arima_predictions_test = arima_model_test.forecast(steps=4)

print("ARIMA predictions:")
print(arima_predictions_test)

print("Errors of the ARIMA predictions:")

meanaverageError_ARIMATest = mean_absolute_error(
    arima_testing_test, arima_predictions_test
)
rootmeanSquaredError_ARIMATest = mean_squared_error(
    arima_testing_test, arima_predictions_test
) ** 0.5
r_squared_ARIMATest = r2_score(
    arima_testing_test, arima_predictions_test
)

print("Mean Absolute Error:", meanaverageError_ARIMATest)
print("Root Mean Squared Error:", rootmeanSquaredError_ARIMATest)
print("R-squared:", r_squared_ARIMATest)



# Fitting the model with the same for loop and 446 observations used with Exponential Smoothing Earlier
# Creates a list to collect the results for the model
ARIMA_results = []
ARIMA_failed_combinations = 0

# This 'for' loop goes through each individual Location and Bedroom combination in the data. 
for location, bedroom in location_bedroom_combinations.values:
    # combination_data extracts the values from each of these combinations
    ARIMA_combination_data = df_model[
        (df_model["Location"] == location) &
        (df_model["Number of Bedrooms"] == bedroom)
    # The data is sorted chronologically by Quarter
    ].sort_values("Quarter Number")

    # If the combined data isn't available across all 24 quarters, it is dropped. The model is just working with the 446 available.
    if len(ARIMA_combination_data) != 24:
        continue
    
    # Splits this combnined data into training and testing subsets.
    ARIMA_training_data = ARIMA_combination_data["VALUE"].iloc[:20]
    ARIMA_testing_data = ARIMA_combination_data["VALUE"].iloc[20:]

    # Sets the quarters of 2020Q1 - 2024Q4 as the index for the training data.
    ARIMA_training_data.index = pd.PeriodIndex(
        ARIMA_combination_data["Quarter"].iloc[:20],
        freq="Q"
    )

    # Try means that the model will attempt to execute this training of the ARIMA model for all combinations, regardless of whether some of the combinations are unsuccessful.
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            ARIMA_model = ARIMA(
                ARIMA_training_data,

                # The Three 1's in ARIMA represent the following:
                # First 1: P: Uses a previous observation to make the next
                # Second 1: D: Differences the data once to make the series more stationary
                # Third 1: Q: Uses a forecast error in the model
                order=(1, 1, 1),
                trend="t"
            ).fit()

        ARIMA_predictions = ARIMA_model.forecast(steps=4)

        #Errors of the ARIMA predictions
        meanaverageError_ARIMA = mean_absolute_error(ARIMA_testing_data, ARIMA_predictions)

        rootmeanSquaredError_ARIMA = mean_squared_error(ARIMA_testing_data, ARIMA_predictions) ** 0.5

        r_squared_ARIMA = r2_score(ARIMA_testing_data, ARIMA_predictions)

        ARIMA_results.append({
            "Location": location,
            "Bedrooms": bedroom,
            "Mean Average Error": meanaverageError_ARIMA,
            "Root Mean Squared Error": rootmeanSquaredError_ARIMA,
            "R-squared": r_squared_ARIMA
        })
    
    # If a combination fails, the counter increases and the loop continues.
    except Exception as error:
        ARIMA_failed_combinations += 1
        print(f"Failed: {location}, {bedroom} - {error}")

print("Successful models:", len(ARIMA_results))
print("Failed models:", ARIMA_failed_combinations)

# Converts the results from the for loop into a new DataFrame, df_ARIMA_results
df_ARIMA_results = pd.DataFrame(ARIMA_results)
print(df_ARIMA_results.head())

# As there are 446 results, this summarises the Mean Average Error, Root Mean Squared Error and R-Squared calculations by getting their averages
print(df_ARIMA_results[
    ["Mean Average Error", "Root Mean Squared Error", "R-squared"]
].mean())

# Shows statistical information about the R-squared calculations
print(df_ARIMA_results["R-squared"].describe())

positive_r_squared_ARIMA = (
    df_ARIMA_results["R-squared"] > 0
).sum()

print("Positive R-squared:", positive_r_squared_ARIMA)
print("Negative or zero R-squared:", 446 - positive_r_squared_ARIMA)



# Part 2 Section 3: Affordability Classification Evaluation using Confusion Matrices, Precision Score, Recall Score and F1 Score

# Relevant imports
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)

# Benchmark monthly net income (€2,300/mo -> €805/mo max affordable rent at 35%)
benchmark_income = 2300.0
affordability_threshold = benchmark_income * 0.35

# Identify which (Location, Number of Bedrooms) pairs have full 24-quarter history
full_history_pairs = set(quarter_counts[quarter_counts == 24].index)
# Creates a dictionary which the prediction results will be stored in
arima_test_cache = {}

# Loops through each of the 446 pairs that have full location and Number of Bedrooms history, extracting the location as "loc" and the Number of Bedrooms as "bed" for each
for loc, bed in full_history_pairs:
    # Filters the data chronologically with the location and number of bedrooms values for each
    series_data = df_model[
        (df_model["Location"] == loc) &
        (df_model["Number of Bedrooms"] == bed)
    ].sort_values("Quarter Number")

    # Takes a copy of the df_model data using the first 20 quarters as training.
    train_s = series_data["VALUE"].iloc[:20].copy()
    # Attaches quarterly timestamps to train_s
    train_s.index = pd.PeriodIndex(series_data["Quarter"].iloc[:20], freq="Q")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        # Fits the ARIMA model
        m = ARIMA(train_s, order=(1, 1, 1), trend="t").fit()
    # Forecasts the 4 quarters of 2025
    arima_test_cache[(loc, bed)] = m.forecast(steps=4).values

# Runs the trained Multiples Linear REgression model on the testing data (2025 data)
mlr_all_test_preds = linear_regression_model.predict(X_test)
hybrid_test_preds = []

# Loops through the testing data row by row
for idx, (_, row) in enumerate(X_test.iterrows()):

    # Extracts the Location and Number of Bedrooms for each row
    pair = (row["Location"], row["Number of Bedrooms"])

    # Checks if the pair has a full ARIMA forecast saved in the dictionary arima_test_cache
    if pair in arima_test_cache:
        step_idx = int(row["Quarter Number"]) - 21
        hybrid_test_preds.append(arima_test_cache[pair][step_idx])
    # If the pair had limited history and therefore was not saved in arima_test_cache due to limited data:
    else:
        # Uses the Multiples Linear Regression prediction instead
        hybrid_test_preds.append(mlr_all_test_preds[idx])

hybrid_test_preds = np.array(hybrid_test_preds)

# Checks the actual 2025 rents and predicted 2025 rents against the 35% threshold
y_test_affordable = (y_test.values <= affordability_threshold).astype(int)
y_pred_affordable = (hybrid_test_preds <= affordability_threshold).astype(int)

# Counts how many exactly correct matches occurred between the actual 2025 values and predicted 2025 values with the various Accuracy tests
acc = accuracy_score(y_test_affordable, y_pred_affordable)
cm = confusion_matrix(y_test_affordable, y_pred_affordable)
precision = precision_score(y_test_affordable, y_pred_affordable)
recall = recall_score(y_test_affordable, y_pred_affordable)
f1 = f1_score(y_test_affordable, y_pred_affordable)


print("\n--- Downstream 35% Affordability Decision Classification (2025 Test Set) ---")
print(f"Benchmark Income: €{benchmark_income:,.2f}/mo | Max Rent (35%): €{affordability_threshold:,.2f}/mo")

# Formats each accuracy score to 4 decimal places
print(f"Accuracy:  {acc:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print("Confusion Matrix:\n", cm)
print("\nClassification Report:\n", classification_report(
    y_test_affordable,
    y_pred_affordable,
    target_names=["Unaffordable (>35%)", "Affordable (<=35%)"]
))

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Unaffordable (>35%)", "Affordable (<=35%)"]
)
disp.plot(cmap="Blues")
plt.title("35% Affordability Decision Confusion Matrix (Hybrid ARIMA + MLR)")
plt.show()




#-----------------------------------------------------------------------------------------------
# Part 3: Making Future Predictions of 2026 Rental Values using Best Accuracy Algoritm: ARIMA                 
#-----------------------------------------------------------------------------------------------

# Creates a function named predict_rent that stores the users' selected location and number of bedrooms.
def predict_rent(location, bedrooms, target_quarter="2026Q1"):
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
        return round(float(forecast), 2), "ARIMA (24-quarter history)"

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

def get_user_location():
    # Creates an alphabetical list of all 374 available locations
    available_locations = sorted(df_model["Location"].unique())

    # This is a case-insensitive search for the location typed in by the user in the available_locations list.
    while True:
            search = input("\nEnter a town, city, or county name (e.g., Sligo, Dublin): ").strip()
            matches = [loc for loc in available_locations if search.lower() in loc.lower()]

            if not matches:
                print("No matching locations found. Please try another spelling.")
                continue
            
            # Prints the number of matching locations found in available locations. If a user types in "sligo", all locations that contain "sligo" will be found.
            print(f"\nFound {len(matches)} matching location(s):")

            # Numbers the top 15 matches from 1-15. This means that when a user is selecting one of the options, they only have to type in its' number (1-15)
            for i, loc in enumerate(matches[:15], start=1):
                # Prints i which represents the locations' number (1-15), and loc (the location name itself)
                print(f"  {i}. {loc}")
            
            if len(matches) > 15:
                print("  ... (showing top 15 — type a more specific name to narrow down)")

            # Prints the statement to allow the user to choose a location
            choice = input("Enter the number of your chosen location (or 'r' to search again): ").strip()
            # r allows the user to search again
            if choice.lower() == "r":
                continue

            # Checks that every character in the choice is a number. The input "2" is converted to the number 2 for instance, and the model checks whether 2 is between 1-15. The return statement then exits the while loop.
            if choice.isdigit() and 1 <= int(choice) <= min(len(matches), 15):
                return matches[int(choice) - 1]
            # Where the choice doesn't meet this criteria, the message below is displayed. The while loop then runs again.
            print("Invalid selection. Try again.")


def get_income_bracket():
    # Defines the following monthly income brackets rather than asking the user to enter their exact monthly amount. The first value in each of the 4 tuples is the label. The 2nd, 3rd and 4th values represent low, medium or high incomes within these brackets.
    brackets = [
        ("Under €2,000", 1500, 1750, 1999),
        ("€2,000 - €2,499", 2000, 2250, 2499),
        ("€2,500 - €2,999", 2500, 2750, 2999),
        ("€3,000 - €3,499", 3000, 3250, 3499),
        ("€3,500 - €4,499", 3500, 4000, 4499),
        ("€4,500 or more", 4500, 5000, 5500),
    ]

    print("\nSelect Your Monthly Net (Take-Home) Income Range:")

    # Displays only the label range for now out of the 4 values within each bracket.
    for i, (label, _, _, _) in enumerate(brackets, start=1):
        # Prints the label and the index number representing it (1-6)
        print(f"  {i}. {label}")

    while True:
        # Asks the user to enter the index "i" number of their chosen income bracket
        choice = input("Enter choice (1-6): ").strip()

        # If the choice is within the defined 1-6 range:
        if choice in ["1", "2", "3", "4", "5", "6"]:
            # Changes the choice (1-6) back to Python's format of 0-5 by subtracting 1, and return exits the while loop.
            return brackets[int(choice) - 1]

        # If it is not in the defined 1-6 range, this message shows instructing the user what to do. The while loop repeats.
        print("Please enter a number from 1 to 6.")


def run_rental_calculator():
    # Formatting title that shows as soon as the calcultor runs, displaying ============= (60 equal signs on top, and 60 on the bottom)
    print("\n" + "=" * 60)
    print("   IRISH RENTAL AFFORDABILITY CALCULATOR (2026Q4)")
    print("=" * 60)

    # Calls the selected location from get_user_location above
    location = get_user_location()

    # Calls bracket_label (the first value from each tuple), low_inc (the second value from each tuple), mid_inc (the third value from each tuple) and high_inc (the fourth value from each tuple) individually
    bracket_label, low_inc, mid_inc, high_inc = get_income_bracket()

    print(f"\n2026Q4 Rent Forecast for {location} | Income: {bracket_label}")
    print("-" * 60)

    bedroom_options = ["One bed", "Two bed", "Three bed", "Four plus bed"]
    # Creates an empty Dictionary named Forecasts to store the predicted rental values for each Number of Bedrooms category
    forecasts = {}

    # The loop runs for each category in Bedroom options defined above
    for bed in bedroom_options:

        # Calls the predict_rent function defined earlier in Part 3, and specifies the chosen location and Number of Bedrooms category used in this run
        rent, model_used = predict_rent(location, bed)
        # Adds a new value to the forecasts dictionary for each Number of Bedrooms category, storing the rental prection
        forecasts[bed] = rent
        # Calculates the amount of the users' monthly income left over after rent is deducted, using the middle value from the income bracket selected.
        leftover_mid = round(mid_inc - rent, 2)
        # Calculates the percentage of the middle income amount spent on rent.
        share_pct = round((rent / mid_inc) * 100, 1)

        # Formats a table showing the Number of Bedrooms, the monthly Rent, the amount left over, and the percentage of income spent on the rent
        # <14 left-aligns the Number of Bedrooms category in a box 14 characters wide
        # >8 right aligns the rental value in a box 8 characters wide, the comma is for values over 1000 (e.g. 1000 becomes 1,000) and .2f forces two decimal places to show.
        print(f"  {bed:<14} | €{rent:>8,.2f}/mo | Leftover (mid): €{leftover_mid:>8,.2f} ({share_pct}% of income)")

    print("-" * 60)
    # Creates a new list called affordable_whole, 
    affordable_whole = []
    # Loops through every pair of Number of Bedrooms and Rental Values in the forecasts dictionary
    for bed, rent in forecasts.items():
        # Tests whether the rent is less than or equal to 35% of the users' income
        if (rent / mid_inc) <= 0.35:
            # If the above is true, the model adds this Number of Bedrooms Category to affordable_whole as a potential option
            affordable_whole.append(bed)
    
    # Estimate per-room rent for a 3-bed and 4-bed house share by dividing three bed and four plus bed entries by 3 or 4, and keeps 2 decimal places
    share_3bed = round(forecasts["Three bed"] / 3, 2)
    share_4bed = round(forecasts["Four plus bed"] / 4, 2)

    # If there was something added to the affordable_whole list:
    if affordable_whole:
        print(f"Recommendation: AFFORDABLE SOLE TENANCY")
        # Joins the entries in affordable_whole into one string, separated by commas
        print(f"  Within the 35% income guideline, you can afford: {', '.join(affordable_whole)}.")

    else:
        print(f"Recommendation: CONSIDER HOUSE SHARING")
        print(f"  Sole tenancies exceed 35% of your midpoint net income (€{mid_inc:,.2f}).")

    # Prints calculations of 3 or 4 bed house share prices, keeping 2 decimal places, and showing what percentage of the income it involves.
    print(f"  Estimated House-Share Room Costs (from Rental Index):")
    print(f"    - Room in a 3-bed share: ~€{share_3bed:,.2f}/mo ({round((share_3bed / mid_inc) * 100, 1)}% of income)")
    print(f"    - Room in a 4-bed share: ~€{share_4bed:,.2f}/mo ({round((share_4bed / mid_inc) * 100, 1)}% of income)")
    print("=" * 60)

run_rental_calculator()
