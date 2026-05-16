# deep_knn_diabetes.py

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# -------------------------------
# 1️⃣ Load Dataset
# -------------------------------
# Pima Indians Diabetes dataset (CSV format)
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
columns = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
           "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"]

data = pd.read_csv(url, names=columns)

X = data.drop("Outcome", axis=1).values
y = data["Outcome"].values

# -------------------------------
# 2️⃣ Train-Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# 3️⃣ Scale Features
# -------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -------------------------------
# 4️⃣ Deep Learning Feature Extractor
# -------------------------------
# Simple feedforward neural network to generate embeddings
feature_model = Sequential([
    Dense(16, input_dim=8, activation='relu'),
    Dense(8, activation='relu')  # Output features (embedding)
])

# Forward pass to get embeddings
features_train = feature_model.predict(X_train_scaled)
features_test = feature_model.predict(X_test_scaled)

# -------------------------------
# 5️⃣ k-NN on Deep Features
# -------------------------------
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(features_train, y_train)
y_pred = knn.predict(features_test)

# -------------------------------
# 6️⃣ Evaluate
# -------------------------------
accuracy = accuracy_score(y_test, y_pred)
print("✅ Accuracy:", accuracy)
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# -------------------------------
# 7️⃣ Sample Prediction
# -------------------------------
sample = np.array([[2, 120, 70, 20, 79, 25.5, 0.5, 33]])  # Example input
sample_scaled = scaler.transform(sample)
sample_features = feature_model.predict(sample_scaled)
sample_pred = knn.predict(sample_features)
print("\n🌡️ Sample Prediction:", "Diabetic" if sample_pred[0]==1 else "Non-Diabetic")
