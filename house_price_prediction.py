import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Machine Learning tools
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# ==========================================
# 1. LOAD & EXPLORE THE DATASET
# ==========================================
print("--- Loading Data ---")
california = fetch_california_housing(as_frame=True)
df = california.frame

# Display the first 5 rows
print(df.head())

# Basic info to check for data types and missing values
print("\n--- Data Info ---")
print(df.info())

# Check for explicit missing values
print("\nMissing values per column:")
print(df.isnull().sum())

# ==========================================
# 2. PREPROCESS & SPLIT DATA
# ==========================================
# Features (X) and Target variable (y - House Value)
X = df.drop(columns=['MedHouseVal'])
y = df['MedHouseVal']

# Split into Training (80%) and Testing (20%) sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Feature Scaling (Normalization)
# Linear Regression is sensitive to the scale of input features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\nTraining set size: {X_train.shape[0]} samples")
print(f"Testing set size: {X_test.shape[0]} samples")

# ==========================================
# 3. TRAIN THE MODEL
# ==========================================
print("\n--- Training Linear Regression Model ---")
model = LinearRegression()
model.fit(X_train_scaled, y_train)

# ==========================================
# 4. EVALUATE PREDICTIONS
# ==========================================
# Make predictions on the test set
y_pred = model.predict(X_test_scaled)

# Calculate Evaluation Metrics
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n--- Model Performance Metrics ---")
print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
print(f"R-squared (R2 Score): {r2:.4f}")

# ==========================================
# 5. VISUALIZE RESULTS
# ==========================================
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.3, color='purple')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color='red', lw=2)
plt.xlabel("Actual Prices ($100k's)")
plt.ylabel("Predicted Prices ($100k's)")
plt.title("Actual vs Predicted House Prices")
plt.show()