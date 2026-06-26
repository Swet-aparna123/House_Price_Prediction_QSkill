import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import fetch_california_housing
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ==========================================
# STEP 1: Load the Dataset & Explore Distributions
# ==========================================
print("--- Step 1: Loading Dataset ---")
# Using California Housing as a modern, built-in alternative to Boston Housing
housing = fetch_california_housing(as_frame=True)
df = housing.frame

# Display the first few rows and basic information
print(df.head())
print(df.info())

# Simple visualization of target variable (House Value) distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["MedHouseVal"], kde=True)
plt.title("Distribution of House Prices")
plt.xlabel("Median House Value")
plt.ylabel("Frequency")
plt.savefig("price_distribution.png")  # Saves the plot to your folder
print("Saved price_distribution.png to project folder.\n")


# ==========================================
# STEP 2: Handle Missing Data & Preprocess Inputs
# ==========================================
print("--- Step 2: Preprocessing Data ---")
# Check for missing values
print(f"Missing values per column:\n{df.isnull().sum()}\n")

# Separate features (X) and target variable (y)
X = df.drop(columns=["MedHouseVal"])
y = df["MedHouseVal"]

# Normalize the input features using StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# ==========================================
# STEP 3: Split into Train/Test Sets
# ==========================================
print("--- Step 3: Splitting Dataset ---")
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)
print(f"Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}\n")


# ==========================================
# STEP 4: Train a Regression Model
# ==========================================
print("--- Step 4: Training Linear Regression Model ---")
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)
print("Model training complete.\n")


# ==========================================
# STEP 5: Evaluate Predictions
# ==========================================
print("--- Step 5: Evaluating Model ---")
# Make predictions on the test set
y_pred = model.predict(X_test)

# Calculate evaluation metrics
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"R-squared Score (R2): {r2:.4f}")
