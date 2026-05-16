# rain_prediction.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# -------------------------------
# 1️⃣ Load Dataset
# -------------------------------

data = pd.read_csv(r"D:\ML PROJECTS AND DATA\Rain prediction\weatherAUS.csv")

# -------------------------------
# 2️⃣ Data Preprocessing
# -------------------------------
# Drop rows with missing target values
data = data.dropna(subset=["RainTomorrow"])

# Fill missing values
data = data.fillna(method='ffill')

# Convert categorical data to numeric
le = LabelEncoder()
data["RainToday"] = le.fit_transform(data["RainToday"])
data["RainTomorrow"] = le.fit_transform(data["RainTomorrow"])

# Select important features (you can adjust these)
features = ["MinTemp", "MaxTemp", "Rainfall", "Evaporation", "WindSpeed9am",
            "WindSpeed3pm", "Humidity9am", "Humidity3pm", "Pressure9am",
            "Pressure3pm", "Temp9am", "Temp3pm", "RainToday"]

X = data[features]
y = data["RainTomorrow"]

# -------------------------------
# 3️⃣ Train-Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# -------------------------------
# 4️⃣ Model Building
# -------------------------------
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# -------------------------------
# 5️⃣ Model Evaluation
# -------------------------------
y_pred = model.predict(X_test)

print("✅ Model Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# -------------------------------
# 6️⃣ Save the Model
# -------------------------------
joblib.dump(model, "D:\\ML PROJECTS AND DATA\\Rain prediction\\rain_prediction_model.pkl")
print("\n💾 Model saved as 'rain_prediction_model.pkl'")

# -------------------------------
# 7️⃣ Test with Sample Input
# -------------------------------
sample_data = np.array([[15.0, 26.0, 3.0, 5.0, 10.0, 15.0, 85.0, 60.0, 1015.0, 1010.0, 20.0, 25.0, 1]])
prediction = model.predict(sample_data)
print("\n🌦️ Will it rain tomorrow?", "Yes" if prediction[0] == 1 else "No")
