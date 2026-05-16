# california_housing.py

import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# -------------------------------
# 1️⃣ Load the California Housing dataset
# -------------------------------
data = fetch_california_housing(as_frame=True)
df = data.frame

print("✅ Dataset loaded successfully!")
print("Shape:", df.shape)
print("Columns:", list(df.columns))
print("\nSample data:\n", df.head())

# -------------------------------
# 2️⃣ Separate features (X) and target (y)
# -------------------------------
X = df.drop("MedHouseVal", axis=1)
y = df["MedHouseVal"]

# -------------------------------
# 3️⃣ Split into training and testing sets
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# 4️⃣ Standardize the features
# -------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -------------------------------
# 5️⃣ Train a Random Forest Regressor
# -------------------------------
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)

# -------------------------------
# 6️⃣ Evaluate the model
# -------------------------------
y_pred = model.predict(X_test_scaled)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n✅ Model Evaluation:")
print("Mean Squared Error:", mse)
print("R² Score:", r2)

# -------------------------------
# 7️⃣ Test with a sample input
# -------------------------------
sample = X_test.iloc[0:1]
sample_scaled = scaler.transform(sample)
predicted_value = model.predict(sample_scaled)

print("\n🏡 Sample Input Features:\n", sample)
print("\n💰 Predicted Median House Value:", predicted_value[0])

# -------------------------------
# 8️⃣ (Optional) Save model for future use
# -------------------------------
import joblib
joblib.dump(model, "california_housing_model.pkl")
print("\n💾 Model saved as 'california_housing_model.pkl'")
