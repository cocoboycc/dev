import numpy as np

np.random.seed(42)

# ==========================================
# 1. Generate artificial training data
# ==========================================

samples = 3000

video = np.random.randint(0, 2, samples)
trigger = np.random.randint(0, 2, samples)
bi_score = np.random.choice([1, 10], samples)
board_member = np.random.randint(0, 2, samples)
drive_recorder = np.random.randint(0, 2, samples)

# Normalize BI score
bi_normalized = bi_score / 10

# Five input features
X = np.column_stack((
    video,
    trigger,
    bi_normalized,
    board_member,
    drive_recorder
))

# Artificial target score
# Board membership deliberately has no direct influence:
# professional status should not determine feedback quality.

y = (
    0.15 * video +
    0.15 * trigger +
    0.50 * bi_normalized +
    0.10 * drive_recorder +
    0.10 * (video * trigger)
)

# Add noise
y += np.random.normal(0, 0.02, samples)

y = np.clip(y, 0, 1).reshape(-1, 1)


# ==========================================
# 2. Training / testing split
# ==========================================

indices = np.random.permutation(samples)

train_indices = indices[:2400]
test_indices = indices[2400:]

X_train = X[train_indices]
y_train = y[train_indices]

X_test = X[test_indices]
y_test = y[test_indices]


# ==========================================
# 3. Dense layer
# ==========================================

class Layer_Dense:

    def __init__(self, n_inputs, n_neurons):

        self.weights = np.random.randn(
            n_inputs, n_neurons
        ) * np.sqrt(2 / n_inputs)

        self.biases = np.zeros((1, n_neurons))

    def forward(self, inputs):

        self.inputs = inputs

        self.output = np.dot(
            inputs, self.weights
        ) + self.biases

    def backward(self, dvalues):

        self.dweights = np.dot(
            self.inputs.T, dvalues
        )

        self.dbiases = np.sum(
            dvalues, axis=0, keepdims=True
        )

        self.dinputs = np.dot(
            dvalues, self.weights.T
        )


# ==========================================
# 4. ReLU activation
# ==========================================

class Activation_ReLU:

    def forward(self, inputs):

        self.inputs = inputs

        self.output = np.maximum(0, inputs)

    def backward(self, dvalues):

        self.dinputs = dvalues.copy()

        self.dinputs[self.inputs <= 0] = 0


# ==========================================
# 5. Sigmoid activation
# ==========================================

class Activation_Sigmoid:

    def forward(self, inputs):

        self.output = 1 / (1 + np.exp(-np.clip(inputs, -500, 500)))

    def backward(self, dvalues):

        self.dinputs = (
            dvalues *
            self.output *
            (1 - self.output)
        )


# ==========================================
# 6. Neural network architecture
# ==========================================

dense1 = Layer_Dense(5, 16)
activation1 = Activation_ReLU()

dense2 = Layer_Dense(16, 8)
activation2 = Activation_ReLU()

dense3 = Layer_Dense(8, 4)
activation3 = Activation_Sigmoid()

dense4 = Layer_Dense(4, 1)


# ==========================================
# 7. Training with backpropagation
# ==========================================

learning_rate = 0.01

for epoch in range(5001):

    # Forward propagation

    dense1.forward(X_train)
    activation1.forward(dense1.output)

    dense2.forward(activation1.output)
    activation2.forward(dense2.output)

    dense3.forward(activation2.output)
    activation3.forward(dense3.output)

    dense4.forward(activation3.output)

    predictions = dense4.output

    # Calculate Mean Squared Error

    loss = np.mean((predictions - y_train)**2)

    # Backward propagation

    dvalues = 2 * (predictions - y_train) / len(X_train)

    dense4.backward(dvalues)

    activation3.backward(dense4.dinputs)
    dense3.backward(activation3.dinputs)

    activation2.backward(dense3.dinputs)
    dense2.backward(activation2.dinputs)

    activation1.backward(dense2.dinputs)
    dense1.backward(activation1.dinputs)

    # Gradient descent

    for layer in [dense1, dense2, dense3, dense4]:

        layer.weights -= learning_rate * layer.dweights
        layer.biases -= learning_rate * layer.dbiases

    if epoch % 500 == 0:

        print(
            f"Epoch: {epoch}, "
            f"Training Loss: {loss:.6f}"
        )


# ==========================================
# 8. Evaluate test dataset
# ==========================================

dense1.forward(X_test)
activation1.forward(dense1.output)

dense2.forward(activation1.output)
activation2.forward(dense2.output)

dense3.forward(activation2.output)
activation3.forward(dense3.output)

dense4.forward(activation3.output)

test_predictions = dense4.output

test_loss = np.mean((test_predictions - y_test)**2)

print("\nTest MSE:", test_loss)


# ==========================================
# 9. Evaluate a new feedback entry
# ==========================================

# Example:
# Video = YES
# Trigger = YES
# BI score = 10
# Board member = NO
# Drive recorder = YES

new_feedback = np.array([
    [1, 1, 1.0, 0, 1]
])

# Forward propagation

dense1.forward(new_feedback)
activation1.forward(dense1.output)

dense2.forward(activation1.output)
activation2.forward(dense2.output)

dense3.forward(activation2.output)
activation3.forward(dense3.output)

dense4.forward(activation3.output)

# Convert normalized output into percentage

score = np.clip(dense4.output[0, 0], 0, 1) * 100

print("\n========== BMW FEEDBACK EVALUATION ==========")

print("Video/picture: YES")
print("Trigger: YES")
print("BI score: 10")
print("Board member: NO")
print("Drive recorder: YES")

print(f"\nPredicted quality score: {score:.2f}/100")
