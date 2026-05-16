# non_linearly_separable.py

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Perceptron

# XOR data
X = np.array([[0,0],[0,1],[1,0],[1,1]])
y = np.array([0,1,1,0])

# Train perceptron
model = Perceptron(max_iter=1000, eta0=0.1)
model.fit(X, y)

# Plot
for i in range(len(y)):
    color = 'blue' if y[i] == 0 else 'red'
    plt.scatter(X[i,0], X[i,1], color=color)

# Decision boundary attempt
x_vals = np.linspace(-0.5, 1.5, 100)
try:
    y_vals = -(model.coef_[0][0] * x_vals + model.intercept_) / model.coef_[0][1]
    plt.plot(x_vals, y_vals[0], '--k')
except:
    pass

plt.title("Non-Linearly Separable Data (XOR Gate)")
plt.xlabel("x1")
plt.ylabel("x2")
plt.show()

print("Predictions:", model.predict(X))
