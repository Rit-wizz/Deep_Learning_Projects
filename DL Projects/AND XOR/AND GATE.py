import numpy as np

# Input data and output labels
X = np.array([[0,0],[0,1],[1,0],[1,1]])
y = np.array([0,0,0,1])

# Initialize weights and bias
w = np.random.rand(2)
b = np.random.rand(1)
lr = 0.1  # learning rate

# Step activation function
def step(x):
    return 1 if x >= 0 else 0

# Training
for epoch in range(20):
    for i in range(len(X)):
        z = np.dot(X[i], w) + b
        y_pred = step(z)
        error = y[i] - y_pred
        w += lr * error * X[i]
        b += lr * error

print("Final Weights:", w)
print("Final Bias:", b)

# Testing
print("\nAND Gate Results:")
for i in range(len(X)):
    z = np.dot(X[i], w) + b
    print(f"{X[i]} => {step(z)}")
