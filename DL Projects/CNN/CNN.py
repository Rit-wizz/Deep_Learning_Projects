import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Flatten
from tensorflow.keras.utils import to_categorical

# -------------------------------
# 1. Load MNIST dataset
# -------------------------------
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# -------------------------------
# 2. Preprocess the data
# -------------------------------
# Flatten images from 28x28 to 784
x_train = x_train.reshape(60000, 784).astype('float32') / 255
x_test = x_test.reshape(10000, 784).astype('float32') / 255

# One-hot encoding labels
n_classes = 10
print("Shape before one-hot encoding:", y_train.shape)

y_train = to_categorical(y_train, n_classes)
y_test = to_categorical(y_test, n_classes)

print("Shape after one-hot encoding:", y_train.shape)

# -------------------------------
# 3. Build the Neural Network
# -------------------------------
model = Sequential()
model.add(Dense(100, input_shape=(784,), activation='relu'))
model.add(Dense(10, activation='softmax'))

# Show model structure
model.summary()

# -------------------------------
# 4. Compile the model
# -------------------------------
model.compile(
    loss='categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

# -------------------------------
# 5. Train the model
# -------------------------------
model.fit(
    x_train, y_train,
    batch_size=120,
    epochs=10,
    validation_data=(x_test, y_test)
)





