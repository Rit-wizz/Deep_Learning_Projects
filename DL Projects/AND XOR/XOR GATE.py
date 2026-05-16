import numpy as np

# XOR input and output
X = np.array([[0,0],[0,1],[1,0],[1,1]])
y = np.array([[0],[1],[1],[0]])

# Sigmoid activation function
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

# Initialize weights and biases
np.random.seed(42)
w1 = np.random.rand(2, 2)  # input -> hidden
b1 = np.random.rand(1, 2)
w2 = np.random.rand(2, 1)  # hidden -> output
b2 = np.random.rand(1, 1)
lr = 0.1  # learning rate

# Train for 10,000 epochs
for epoch in range(10000):
    # Forward pass
    hidden_input = np.dot(X, w1) + b1
    hidden_output = sigmoid(hidden_input)
    final_input = np.dot(hidden_output, w2) + b2
    final_output = sigmoid(final_input)

    # Backpropagation
    error = y - final_output
    d_output = error * sigmoid_derivative(final_output)
    d_hidden = d_output.dot(w2.T) * sigmoid_derivative(hidden_output)

    # Update weights and biases
    w2 += hidden_output.T.dot(d_output) * lr
    b2 += np.sum(d_output, axis=0, keepdims=True) * lr
    w1 += X.T.dot(d_hidden) * lr
    b1 += np.sum(d_hidden, axis=0, keepdims=True) * lr

# Test trained model
print("✅ XOR Gate Results after training:")
for i in range(len(X)):
    hidden = sigmoid(np.dot(X[i], w1) + b1)
    output = sigmoid(np.dot(hidden, w2) + b2)
    print(f"{X[i]} => {round(output[0])}")
