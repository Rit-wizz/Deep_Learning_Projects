# -----------------------------
# 1. Import Libraries
# -----------------------------
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

# -----------------------------
# 2. Load and Prepare Data
# -----------------------------
data = pd.read_csv(r'C:\Users\hp\OneDrive\Desktop\monthly_milk_production.csv')

# Ensure correct datetime format
data['Date'] = pd.to_datetime(data['Date'])
data.set_index('Date', inplace=True)

# Extract production values
production = data['Production'].astype(float).values.reshape(-1, 1)

# Scale values between 0 and 1
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(production)

# -----------------------------
# 3. Create Sequences
# -----------------------------
window_size = 12
X = []
y = []
target_dates = data.index[window_size:]  # Dates for evaluation plotting

for i in range(window_size, len(scaled_data)):
    X.append(scaled_data[i - window_size:i, 0])
    y.append(scaled_data[i, 0])

X = np.array(X)
y = np.array(y)

# -----------------------------
# 4. Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test, dates_train, dates_test = train_test_split(
    X, y, target_dates, test_size=0.2, shuffle=False
)

# Reshape input for LSTM: (samples, timesteps, features)
X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
X_test  = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))

# -----------------------------
# 5. Build LSTM Model
# -----------------------------
model = Sequential()
model.add(LSTM(128, return_sequences=True, input_shape=(X_train.shape[1], 1)))
model.add(Dropout(0.2))
model.add(LSTM(128))
model.add(Dropout(0.2))
model.add(Dense(1))

model.compile(optimizer='adam', loss='mean_squared_error')

# -----------------------------
# 6. Train the Model
# -----------------------------
history = model.fit(
    X_train, y_train,
    epochs=100,
    batch_size=32,
    validation_split=0.1,
    verbose=1
)

# -----------------------------
# 7. Make Predictions
# -----------------------------
predictions = model.predict(X_test)

# Inverse scaling
predictions = scaler.inverse_transform(predictions).flatten()
y_test_actual = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()

# -----------------------------
# 8. Calculate RMSE
# -----------------------------
rmse = np.sqrt(np.mean((y_test_actual - predictions) ** 2))
print(f"RMSE: {rmse:.2f}")

# -----------------------------
# 9. Plot Results
# -----------------------------
plt.figure(figsize=(12, 5))
plt.plot(dates_test, y_test_actual, label="Actual Production")
plt.plot(dates_test, predictions, label="Predicted Production")
plt.title("Milk Production Forecasting - LSTM Model")
plt.xlabel("Date")
plt.ylabel("Milk Production")
plt.legend()
plt.grid()
plt.show()
