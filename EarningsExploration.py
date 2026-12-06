'''Importing Libraries'''
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit


from keras.models import Sequential
from keras.layers import Input
from keras.layers import Dense
from keras.layers import Activation
from keras.callbacks import EarlyStopping
from keras.utils import set_random_seed 

set_random_seed(42)


'''----------------------Loading and exploring Data------------------------------'''

#reading the dataset to python 
df = pd.read_csv('Earnings_Hours_Labour_Employment.csv')

#printing the total number of rows and columns in the dataset
print ("Total rows:", len(df))
print ("Total columns:", len(df.columns))

#Printing the first and last 5 rows of the dataset
print("\nFirst five rows:")
print(df.head())
print("\nLast five row:")
print(df.tail())

#printing the column names of the dataset
print("\nColumn names:")
print(df.columns.tolist())

#printing the shape of the dataset
print("\nDataset Shape: ")
print(df.shape)

#Displaying informaiton aobut columns and data types
print("\nDataset Information: ")
df.info()

#printing the number of unique values
print("\nUnique values per column: ")
print(df.nunique())

#printing the number of null values
print("\nMissing values per column: ")
print(df.isnull().sum())

'''-----------------------Checking Statistics-----------------------'''
#displaying the statistics and their available values
summary = (
    df.groupby("Statistic Label")["VALUE"]
    .agg(
        total_rows="size",
        available_values="count"
    )
    .reset_index()
)
#printing Statistics Summary
print("\nStatistics Summary: ")
print(summary.to_string(index=False))

'''-------------------Exploring Average Weekly Earnings----------------------------------'''

earnings_df =df[
    df["Statistic Label"] == "Average Weekly Earnings"
].copy()

#Printing Earningss statistics
print("\nEARNINGS Statistics: ")
print(earnings_df["VALUE"].describe())

#Printing Total rows and available earnings values
print("\nWeekly Earnings Data: ")
print("Total rows:", len(earnings_df))
print("Available values:", earnings_df["VALUE"].notna().sum())
print("Missing values: ", earnings_df["VALUE"].isna().sum())

#Printing Employee Categories
print("\nEmployee Categories: ")
print(earnings_df["Type of Employee"].unique())

'''----------------------Investiationg missing values------------------'''
#Inspecting distribution of observations
summary = (
    earnings_df
    .groupby([
        "Economic Sector NACE Rev 2",
        "Type of Employee"
    ])["VALUE"]
    .agg(
        available="count",
        missing=lambda x: x.isna().sum()
        
    )
    .reset_index()
)

#Total available and missing values for each economic sector and type of employee
sector_summary = (
    summary.groupby("Economic Sector NACE Rev 2")[
        ["available", "missing"]
    ]
    .sum()
)

'''-----------------Visualising DATA-------------------'''

sector_summary[["available","missing"]].plot(
    kind="bar",
    figsize=(12, 6),
    color=["steelblue", "lightcoral"]
)

plt.title("Total Available and Missing Values by Economic Sector")
plt.xlabel("Economic Sector")
plt.ylabel("Number of Observations")
plt.xticks(rotation=45, ha="right")
plt.legend(title="Data Status")
plt.tight_layout()
plt.show()

#Calculate the percentage of missing observations
sector_summary["missing_percentage"] = (
    sector_summary["missing"]/
    (sector_summary["available"] + sector_summary["missing"])
    ) * 100
    
sector_summary = sector_summary.sort_values(
    "missing_percentage",
    ascending=True
)    

#Plot percentage of missing observations
plt.figure(figsize=(12, 8))

plt.barh(
    sector_summary.index,
    sector_summary["missing_percentage"],
    color="coral"
    
)

plt.title("Percentage of Missing Observations by Economic Sector")
plt.xlabel("Missing Observations (%)")
plt.ylabel("Economic Sector")
plt.xlim(0, 100)
plt.tight_layout()
plt.show()


'''Calculating the correlation between time and average weekly earnings - all employees '''

all_employees = earnings_df[
    (earnings_df["Type of Employee"] == "All employees") &
    (earnings_df["Economic Sector NACE Rev 2"] == "All NACE economic sectors")
].copy()

print("\nAll employees ovservations: ", len(all_employees))
print("Available earnings: ", all_employees["VALUE"].notna().sum())

#removing the missing data
correlation_df = all_employees.dropna(subset=["VALUE"]).copy()

#sort by quarter
correlation_df = correlation_df.sort_values("TLIST(Q1)")
correlation_df = correlation_df.reset_index(drop=True)

#Average Earnings Statistics
print("\nAVERAGE NATIONAL Weekly Earnings Statistics: ")
print(correlation_df["VALUE"].describe().round(2))

#Checking for duplicate and missing quarters
quarters = pd.PeriodIndex(correlation_df["Quarter"], freq="Q")

if quarters.has_duplicates:
    raise ValueError("Duplicate quarters found in earnings data.")

expected_quarters =pd.period_range(
    start=quarters.min(),
    end=quarters.max(),
    freq="Q"
)

missing_quarters = expected_quarters.difference(quarters)
print("\nMissing quarters: ", list(missing_quarters))


if len(missing_quarters) > 0:
    raise ValueError("Missing quarters found. Check data before analysis.")

#creating a numberical time variable
correlation_df["Time"] = range(len(correlation_df))

print("\nData for correlation: ")
print(correlation_df[["Quarter", "VALUE"]].head(10))
print("Number of observations: ", len(correlation_df))   

'''----------------Calculating the correlation-------------------'''

correlation = correlation_df["Time"].corr(
    correlation_df["VALUE"]
)

print(f"\nCorrelation coefficient: {correlation:.3f}")

#Calculate and rank correlations with average weekly earnings
print("\nCORRELATION WITH: Average Weekly Earnings: ")

print(
    correlation_df[["Time", "VALUE"]]
    .corr()["VALUE"]
    .abs()
    .sort_values(ascending=False)
)


#Visualising the correlation and regression line
plt.figure(figsize=(12, 6) )

sns.regplot(
    data=correlation_df,
    x="Time",
    y="VALUE",
    scatter_kws={"color": "steelblue", "alpha": 0.7},
    line_kws={"color": "red"}
)

#create year labels for the x-axis
tick_positions = range(0, len(correlation_df), 4)

tick_labels = correlation_df.iloc[
    list(tick_positions)
]["Quarter"].str[:4]

#Display years instead of quarterly observation numbers
plt.xticks(tick_positions, tick_labels, rotation=45)

plt.title(
    f"Time and Average Weekly earnings (r = {correlation:3f}")
plt.xlabel("Year")
plt.ylabel("Average Weekly earnings (€)")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

#Calculating the percentage change in earnings from quarter to quarter
correlation_df["Earnings_Growth"] = (
    correlation_df["VALUE"].pct_change() * 100
)

#Display recent quarterly changes
print(
    correlation_df[
        ["Quarter", "VALUE", "Earnings_Growth"]
        
    ].tail(10)
)

'''visualise quarterly earnings growth'''

plt.figure(figsize=(12, 6))

plt.plot(
    correlation_df["Time"],
    correlation_df["Earnings_Growth"],
    marker="o",
    markersize=3,
    color="steelblue",
)
plt.axhline(
    0,
    color="red",
    linestyle="--",
    label="No Growth"
)

#show fewer quarter lables
plt.xticks(
    tick_positions,
    tick_labels,
    rotation=45
)

plt.title("Quarterly Growth in Average Weekly Earnings")
plt.xlabel("Year")
plt.ylabel("Quarterly Earnings Growth (%)")
plt.legend()

plt.grid(alpha=0.3 )
plt.tight_layout()
plt.show()

'''Calculating and plotting year-on-year percentage growth'''
correlation_df["Annual_Growth"] = (
    correlation_df["VALUE"].pct_change(4) * 100
    
)

print("\nRecent Year-on-Year Earnings Growth: ")
print(
    correlation_df[
        ["Quarter", "VALUE", "Annual_Growth"]
    ].tail(10)
)

#plot year on year earnings growth
plt.figure(figsize=(12, 5))

plt.plot(
    correlation_df["Time"],
    correlation_df["Annual_Growth"],
    marker="o", 
    markersize=3,
    color="darkgreen"
    
)

plt.axhline(0, color="red", linestyle="--", label="No growth")
plt.xticks(tick_positions, tick_labels, rotation=45)
plt.title("Year-on-Year Growth in AVerage Weekly Earnings")
plt.xlabel("Year")
plt.ylabel("Annual Earnings Growth (%)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

'''----------------------Preparing Machine learning Data -----------------------'''

# Independent variable
x = correlation_df[["Time"]]

#Dependent variable
y = correlation_df["VALUE"]

# Calculate the training split
split = int(len(correlation_df)*0.8)

# Training data
X_train = x.iloc[:split]
Y_train = y.iloc[:split]

#Testing data
X_test = x.iloc[split:]
Y_test = y.iloc[split:]

#Display the number of observations
print("Training observations", len(X_train))
print("Testing observations", len(X_test))

'''--------------------Training Linear Regression -----------------'''

#Create the model
linear_model = LinearRegression()

#Train the model
linear_model.fit(X_train, Y_train)

# Generate predictions
linear_predictions = linear_model.predict(X_test)

#Display predictions
print("\nPredicted Weekly Earnings: ")
print(linear_predictions)


'''--------------------Evaluating the model--------------------'''       

mae = mean_absolute_error(
    Y_test, linear_predictions
)    

rmse = np.sqrt(
    mean_squared_error(Y_test, linear_predictions)
)

r2 = r2_score(Y_test, linear_predictions)

print(f"\nlinear Regression Model Results: ")

print(f"Mean absolute Error:  €{mae:.2f}")
print(f"Root Mean Squared Error: €{rmse:.2f}")
print(f"R-Squared: {r2:.3f}")



''''------------------Visualising the Predictions----------------'''

plt.figure(figsize = (12, 6))

plt.plot(
    X_train["Time"],
    Y_train,
    color="steelblue",
    label="Training Data"
)

plt.plot(
    X_test["Time"],
    Y_test,
    color="darkgreen",
    label="Actual Test Data"
)

plt.plot(
    X_test["Time"],
    linear_predictions,
    color="red",
    linestyle="--",
    label="Predicted Earnings"
)

plt.xticks(tick_positions, tick_labels, rotation=45)

plt.title("Linear Regression - Average Weekly Earnings")
plt.xlabel("Year")
plt.ylabel("Average Weekly Earnings (€)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

'''----------------Normalising Data----------------'''

# Reserve 20% of training data for validation
val_split = int(len(X_train) * 0.8)

X_nn_train = X_train.iloc[:val_split]
y_nn_train = Y_train.iloc[:val_split]

X_val = X_train.iloc[val_split:]
y_val = Y_train.iloc[val_split:]

# Create scalers
X_scaler = StandardScaler()
y_scaler = StandardScaler()

# Normalise independent variables
X_train_scaled = X_scaler.fit_transform(X_nn_train)
X_val_scaled = X_scaler.transform(X_val)
X_test_scaled = X_scaler.transform(X_test)

# Normalise dependent variables
y_train_scaled = y_scaler.fit_transform(
    y_nn_train.to_numpy().reshape(-1, 1)
)

y_val_scaled = y_scaler.transform(
    y_val.to_numpy().reshape(-1, 1)
)

'''----------------Creating Neural Network----------------'''

model = Sequential()

# Input layer
model.add(Input(shape=(1,)))

# First hidden layer
model.add(Dense(16))
model.add(Activation('relu'))

# Second hidden layer
model.add(Dense(8))
model.add(Activation('relu'))

# Output layer
model.add(Dense(1))
model.add(Activation('linear'))

model.summary()

'''----------------Compiling Neural Network----------------'''

model.compile(
    loss="mean_squared_error",
    optimizer="adam",
    metrics=["mean_absolute_error"]
)

# Stop training if validation performance stops improving
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=20,
    restore_best_weights=True
)

'''----------------Training Neural Network----------------'''

history = model.fit(
    X_train_scaled,
    y_train_scaled,
    batch_size=8,
    epochs=200,
    validation_data=(X_val_scaled, y_val_scaled),
    callbacks=[early_stop],
    verbose=1
)


'''----------------Evaluating Neural Network----------------'''

# Generate predictions
nn_predictions_scaled = model.predict(X_test_scaled)

# Convert predictions back into euros
nn_predictions = y_scaler.inverse_transform(
    nn_predictions_scaled
).flatten()

# Calculate evaluation metrics
nn_mae = mean_absolute_error(
    Y_test, nn_predictions
)

nn_rmse = np.sqrt(
    mean_squared_error(Y_test, nn_predictions)
)

nn_r2 = r2_score(Y_test, nn_predictions)

print("\nNeural Network Results:")

print(f"Mean Absolute Error: €{nn_mae:.2f}")
print(f"Root Mean Squared Error: €{nn_rmse:.2f}")
print(f"R-Squared: {nn_r2:.3f}")


'''----------------Comparing Machine Learning Models----------------'''

results = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "Neural Network"
    ],
    "MAE": [mae, nn_mae],
    "RMSE": [rmse, nn_rmse],
    "R-Squared": [r2, nn_r2]
})

print("\nMachine Learning Model Comparison:")
print(results.round(3).to_string(index=False))

'''----------------Investigating Prediction Errors----------------'''

prediction_comparison = pd.DataFrame({
    "Quarter": correlation_df["Quarter"].iloc[split:].values,
    "Actual Earnings": Y_test.values,
    "Linear Regression": linear_predictions,
    "Neural Network": nn_predictions
})

# Calculate prediction errors
prediction_comparison["Linear Error"] = (
    prediction_comparison["Actual Earnings"] -
    prediction_comparison["Linear Regression"]
)

prediction_comparison["Neural Network Error"] = (
    prediction_comparison["Actual Earnings"] -
    prediction_comparison["Neural Network"]
)

print("\nDetailed Prediction Comparison:")

print(
    prediction_comparison.round(2).to_string(index=False)
)

'''----------------Feature Engineering----------------'''

feature_df = correlation_df.copy()
feature_df["Quarter_Number"] = pd.PeriodIndex(
    feature_df["Quarter"], freq="Q"
).quarter

# Extract the quarter of the year
feature_df["Quarter_Sin"] = np.sin(
    2 * np.pi * (feature_df["Quarter_Number"] - 1) / 4
)

feature_df["Quarter_Cos"] = np.cos(
    2 * np.pi * (feature_df["Quarter_Number"] - 1) / 4
)

# Earnings from the previous quarter
feature_df["Lag_1"] = feature_df["VALUE"].shift(1)

# Earnings from the same quarter of the previous year
feature_df["Lag_4"] = feature_df["VALUE"].shift(4)

# Average earnings over the previous four quarters
feature_df["Rolling_Mean_4"] = (
    feature_df["VALUE"].shift(1).rolling(4).mean()
)

# Previous quarter's earnings growth
feature_df["Previous_Growth"] = (
    feature_df["Earnings_Growth"].shift(1)
)

# Remove rows with unavailable historical features
feature_df = feature_df.dropna(
    subset=[
        "Lag_1",
        "Lag_4",
        "Rolling_Mean_4",
        "Previous_Growth"
    ]
).copy()

# Display the new features
print("\nFeature Engineering Results:")

print(
    feature_df[
        [
            "Quarter",
            "VALUE",
            "Quarter_Number",
            "Lag_1",
            "Lag_4",
            "Rolling_Mean_4",
            "Previous_Growth"
        ]
    ].tail(10).round(2).to_string(index=False)
)

'''--------Investigating Potential Training Data--------'''

industry_earnings = earnings_df[
    (earnings_df["Type of Employee"] == "All employees") &
    (earnings_df["Economic Sector NACE Rev 2"] != 
     "All NACE economic sectors")
].copy()

# Remove missing earnings values
industry_earnings = industry_earnings.dropna(
    subset=["VALUE"]
)

print("\nTotal Available Training Observations:")
print(len(industry_earnings))

print("\nNumber of Economic Sectors:")
print(industry_earnings["Economic Sector NACE Rev 2"].nunique())

print("\nAvailable Observations by Economic Sector:")

print(
    industry_earnings.groupby(
        "Economic Sector NACE Rev 2"
    )["VALUE"].count().sort_values(ascending=False)
)

'''----------------Preparing Industry Training Data----------------'''

# Identify the overlapping economic sectors
excluded_sectors = [
    "Arts, entertainment, recreation and other service activities (R,S)",
    "Financial, insurance and real estate activities (K,L)",
    "Industry (B to E)"
]

# Remove overlapping sectors
industry_model_df = industry_earnings[
    ~industry_earnings["Economic Sector NACE Rev 2"].isin(
        excluded_sectors
    )
].copy()

# Display the results
print("\nIndustry Training Dataset:")

print("Total observations:", len(industry_model_df))

print(
    "Number of economic sectors:",
    industry_model_df["Economic Sector NACE Rev 2"].nunique()
)

'''----------------Enhanced Linear Regression----------------'''

features = [
    "Time",
    "Quarter_Sin",
    "Quarter_Cos",
    "Lag_1",
    "Lag_4",
    "Rolling_Mean_4",
    "Previous_Growth"
]

X_enhanced = feature_df[features]

Y_enhanced = feature_df["VALUE"]

# Use the original training and testing dates
training_mask = feature_df["Time"] < split

testing_mask = feature_df["Time"] >= split

X_enhanced_train = X_enhanced.loc[training_mask]
Y_enhanced_train = Y_enhanced.loc[training_mask]

X_enhanced_test = X_enhanced.loc[testing_mask]
Y_enhanced_test = Y_enhanced.loc[testing_mask]

# Confirm which features are being used
print("\nFeatures Used in Enhanced Models:")
print(X_enhanced_train.columns.tolist())

print("\nNumber of Features:")
print(X_enhanced_train.shape[1])

print("\nEnhanced Model Data:")

print("Training observations:", len(X_enhanced_train))
print("Testing observations:", len(X_enhanced_test))

# Create the enhanced model
enhanced_model = LinearRegression()

# Train the model
enhanced_model.fit(
    X_enhanced_train,
    Y_enhanced_train
)

# Generate predictions
enhanced_predictions = enhanced_model.predict(
    X_enhanced_test
)



'''----------------Evaluating Enhanced Model----------------'''

enhanced_mae = mean_absolute_error(
    Y_enhanced_test,
    enhanced_predictions
)

enhanced_rmse = np.sqrt(
    mean_squared_error(
        Y_enhanced_test,
        enhanced_predictions
    )
)

enhanced_r2 = r2_score(
    Y_enhanced_test,
    enhanced_predictions
)

print("\nEnhanced Linear Regression Results:")

print(f"Mean Absolute Error: €{enhanced_mae:.2f}")

print(f"Root Mean Squared Error: €{enhanced_rmse:.2f}")

print(f"R-Squared: {enhanced_r2:.3f}")

plt.figure(figsize=(12, 6))

plt.plot(
    feature_df.loc[testing_mask, "Time"],
    Y_enhanced_test,
    color="darkgreen",
    marker="o",
    label="Actual Earnings"
)

plt.plot(
    X_test["Time"],
    linear_predictions,
    color="red",
    linestyle="--",
    label="Original Linear Regression"
)

plt.plot(
    feature_df.loc[testing_mask, "Time"],
    enhanced_predictions,
    color="purple",
    linestyle="--",
    marker="o",
    label="Enhanced Linear Regression"
)

# Display only the testing period
plt.xticks(
    feature_df.loc[testing_mask, "Time"],
    feature_df.loc[testing_mask, "Quarter"],
    rotation=45
)

plt.xlim(
    X_enhanced_test["Time"].min() - 0.5,
    X_enhanced_test["Time"].max() + 0.5
)

plt.title("Impact of Feature Engineering on Earnings Predictions")
plt.xlabel("Quarter")
plt.ylabel("Average Weekly Earnings (€)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

'''--------Enhanced Neural Network Data Preparation--------'''

enhanced_val_split = int(len(X_enhanced_train) * 0.8)

# Training data
X_enhanced_nn_train = X_enhanced_train.iloc[:enhanced_val_split]
y_enhanced_nn_train = Y_enhanced_train.iloc[:enhanced_val_split]

# Validation data
X_enhanced_val = X_enhanced_train.iloc[enhanced_val_split:]
y_enhanced_val = Y_enhanced_train.iloc[enhanced_val_split:]

enhanced_X_scaler = StandardScaler()
enhanced_y_scaler = StandardScaler()

X_enhanced_train_scaled = enhanced_X_scaler.fit_transform(
    X_enhanced_nn_train
)

X_enhanced_val_scaled = enhanced_X_scaler.transform(
    X_enhanced_val
)

X_enhanced_test_scaled = enhanced_X_scaler.transform(
    X_enhanced_test
)

y_enhanced_train_scaled = enhanced_y_scaler.fit_transform(
    y_enhanced_nn_train.to_numpy().reshape(-1, 1)
)

y_enhanced_val_scaled = enhanced_y_scaler.transform(
    y_enhanced_val.to_numpy().reshape(-1, 1)
)

'''--------Creating Enhanced Neural Network--------'''

set_random_seed(42)

enhanced_nn_model = Sequential()

enhanced_nn_model.add(
    Input(shape=(X_enhanced_train_scaled.shape[1],))
)

enhanced_nn_model.add(Dense(16))
enhanced_nn_model.add(Activation("relu"))

enhanced_nn_model.add(Dense(8))
enhanced_nn_model.add(Activation("relu"))

enhanced_nn_model.add(Dense(1))
enhanced_nn_model.add(Activation("linear"))

enhanced_nn_model.summary()

enhanced_nn_model.compile(
    loss="mean_squared_error",
    optimizer="adam",
    metrics=["mean_absolute_error"]
)

enhanced_early_stop = EarlyStopping(
    monitor="val_loss",
    patience=20,
    restore_best_weights=True
)

enhanced_history = enhanced_nn_model.fit(
    X_enhanced_train_scaled,
    y_enhanced_train_scaled,
    batch_size=8,
    epochs=200,
    validation_data=(
        X_enhanced_val_scaled,
        y_enhanced_val_scaled
    ),
    callbacks=[enhanced_early_stop],
    verbose=1
)

'''--------Evaluating Enhanced Neural Network--------'''

enhanced_nn_predictions_scaled = enhanced_nn_model.predict(
    X_enhanced_test_scaled
)

enhanced_nn_predictions = enhanced_y_scaler.inverse_transform(
    enhanced_nn_predictions_scaled
).flatten()

enhanced_nn_mae = mean_absolute_error(
    Y_enhanced_test,
    enhanced_nn_predictions
)

enhanced_nn_rmse = np.sqrt(
    mean_squared_error(
        Y_enhanced_test,
        enhanced_nn_predictions
    )
)



print("\nStatistics Summary: ")
print(summary.to_string(index=False))

print("\nAvailable Statistics:")

print(
    df["Statistic Label"].unique()
)

'''----------------Comparing Enhanced Models----------------'''

enhanced_nn_r2 = r2_score(
    Y_enhanced_test,
    enhanced_nn_predictions
)

print("\nEnhanced Neural Network Results:")

print(f"Mean Absolute Error: €{enhanced_nn_mae:.2f}")
print(f"Root Mean Squared Error: €{enhanced_nn_rmse:.2f}")
print(f"R-Squared: {enhanced_nn_r2:.3f}")

''' Comparing all four models'''

results = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "Neural Network",
        "Enhanced Linear Regression",
        "Enhanced Neural Network"
    ],

    "MAE": [
        mae,
        nn_mae,
        enhanced_mae,
        enhanced_nn_mae
    ],

    "RMSE": [
        rmse,
        nn_rmse,
        enhanced_rmse,
        enhanced_nn_rmse
    ],

    "R-Squared": [
        r2,
        nn_r2,
        enhanced_r2,
        enhanced_nn_r2
    ]
})

results = results.sort_values("MAE")

print("\nComplete Model Comparison:")
print(results.round(3).to_string(index=False))



''' Naive and seasonal naive models '''

naive_predictions = X_enhanced_test["Lag_1"]

seasonal_naive_predictions = X_enhanced_test["Lag_4"]

naive_mae = mean_absolute_error(
    Y_enhanced_test,
    naive_predictions
)

seasonal_naive_mae = mean_absolute_error(
    Y_enhanced_test,
    seasonal_naive_predictions
)

print(f"Naive MAE: €{naive_mae:.2f}")
print(f"Seasonal Naive MAE: €{seasonal_naive_mae:.2f}")




