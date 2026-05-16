# knn_iris.py

import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# -------------------------------
# 1️⃣ Load the Iris dataset
# -------------------------------
iris = load_iris()
X = iris.data
y = iris.target
feature_names = iris.feature_names
target_names = iris.target_names

# -------------------------------
# 2️⃣ Split into train and test sets
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# 3️⃣ Scale features
# -------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -------------------------------
# 4️⃣ Train k-NN classifier
# -------------------------------
k = 5
knn = KNeighborsClassifier(n_neighbors=k)
knn.fit(X_train_scaled, y_train)

# -------------------------------
# 5️⃣ Make predictions
# -------------------------------
y_pred = knn.predict(X_test_scaled)

# -------------------------------
# 6️⃣ Evaluate accuracy
# -------------------------------
accuracy = accuracy_score(y_test, y_pred)
print(f"✅ Accuracy: {accuracy:.4f}\n")
print("Classification Report:\n", classification_report(y_test, y_pred, target_names=target_names))

# -------------------------------
# 7️⃣ Print correct and wrong predictions
# -------------------------------
print("\nCorrect Predictions:")
for i in range(len(y_test)):
    if y_test[i] == y_pred[i]:
        print(f"Sample {i+1}: True = {target_names[y_test[i]]}, Predicted = {target_names[y_pred[i]]}")

print("\nWrong Predictions:")
for i in range(len(y_test)):
    if y_test[i] != y_pred[i]:
        print(f"Sample {i+1}: True = {target_names[y_test[i]]}, Predicted = {target_names[y_pred[i]]}")

# -------------------------------
# 8️⃣ Confusion Matrix (optional)
# -------------------------------
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
