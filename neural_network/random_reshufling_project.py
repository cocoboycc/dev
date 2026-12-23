import numpy as np
import matplotlib.pyplot as plt
from nnfs.datasets import spiral_data
import nnfs

X,y= spiral_data(100, classes=3)
plt.scatter(X[:,0],X[:,1], c=y, cmap="brg")
plt.show()

class Layer_Dense:
    # Layer initialization
    def __init__(self, n_inputs, n_neurons):
        # Initialize weights and biases
        self.weights = 0.01 * np.random.randn(n_inputs, n_neurons)
        self.biases = np.zeros((1, n_neurons))

    # Forward pass
    def forward(self, inputs):
        # Remember input values
        self.inputs = inputs
        # Calculate output values from input ones, weights and biases
        self.output = np.dot(inputs, self.weights) + self.biases

    # Backward pass
    def backward(self, dvalues):
        # Gradients on parameters
        self.dweights = np.dot(self.inputs.T, dvalues)
        self.dbiases = np.sum(dvalues, axis=0, keepdims=True)
        # Gradient on values
        self.dinputs = np.dot(dvalues, self.weights.T)


# ReLU activation
class Activation_ReLU:
    # Forward pass
    def forward(self, inputs):
        # Remember input values
        self.inputs = inputs
        # Calculate output values from inputs
        self.output = np.maximum(0, inputs)

    # Backward pass
    def backward(self, dvalues):
        # Since we need to modify the original variable,
        # let’s make a copy of values first
        self.dinputs = dvalues.copy()
        # Zero gradient where input values were negative
        self.dinputs[self.inputs <= 0] = 0

# Softmax activation
class Activation_Softmax:
 # Forward pass
 def forward(self, inputs):
 # Get unnormalized probabilities
  exp_values = np.exp(inputs - np.max(inputs, axis=1, keepdims=True))
 # Normalize them for each sample
  probabilities = exp_values / np.sum(exp_values, axis=1,keepdims=True)
  self.output = probabilities

# Common loss class
class Loss:
 # Calculates the data and regularization losses
 # given model output and ground truth values
 def calculate(self, output, y):
  # Calculate sample losses
  sample_losses = self.forward(output, y)
  # Calculate mean loss
  data_loss = np.mean(sample_losses)
  # Return loss
  return data_loss

class Loss_CategoricalCrossentropy(Loss):
    # Forward pass
    def forward(self, y_pred, y_true):
        # Number of samples in a batch
        samples = len(y_pred)

        # Clip data to prevent division by 0
        # Clip both sides to not drag mean towards any value
        y_pred_clipped = np.clip(y_pred, 1e-7, 1 - 1e-7)

        # Probabilities for target values -
        # only if categorical labels
        if len(y_true.shape) == 1:
            correct_confidences = y_pred_clipped[
                range(samples),
                y_true
            ]
        # Mask values - only for one-hot encoded labels
        elif len(y_true.shape) == 2:
            correct_confidences = np.sum(
                y_pred_clipped * y_true,
                axis=1
            )

        # Losses
        negative_log_likelihoods = -np.log(correct_confidences)
        return negative_log_likelihoods

    # Backward pass
    def backward(self, dvalues, y_true):
        # Number of samples
        samples = len(dvalues)
        # Number of labels in every sample
        # We'll use the first sample to count them
        labels = len(dvalues[0])

        # If labels are sparse, turn them into one-hot vector
        if len(y_true.shape) == 1:
            y_true = np.eye(labels)[y_true]

        # Calculate gradient
        self.dinputs = -y_true / dvalues
        # Normalize gradient
        self.dinputs = self.dinputs / samples


# Softmax classifier - combined Softmax activation
# and cross-entropy loss for faster backward step
class Activation_Softmax_Loss_CategoricalCrossentropy:
    # Creates activation and loss function objects
    def __init__(self):
        self.activation = Activation_Softmax()
        self.loss = Loss_CategoricalCrossentropy()

    # Forward pass
    def forward(self, inputs, y_true):
        # Output layer's activation function
        self.activation.forward(inputs)
        # Set the output
        self.output = self.activation.output
        # Calculate and return loss value
        return self.loss.calculate(self.output, y_true)

    # Backward pass
    def backward(self, dvalues, y_true):
        # Number of samples
        samples = len(dvalues)
        # If labels are one-hot encoded,
        # turn them into discrete values
        if len(y_true.shape) == 2:
            y_true = np.argmax(y_true, axis=1)
        # Copy so we can safely modify
        self.dinputs = dvalues.copy()
        # Calculate gradient
        self.dinputs[range(samples), y_true] -= 1
        # Normalize gradient
        self.dinputs = self.dinputs / samples

class Optimizer_SGD: 
    def __init__(self, learning_rate=1., decay=0., momentum=0. ):
        self.learning_rate= learning_rate
        self.current_learning_rate= learning_rate
        self.decay= decay
        self.iterations=0
        self.momentum= momentum

    def pre_update_params(self): 
        if self.decay: 
           self.current_learning_rate= self.learning_rate* (1/(1+ self.decay*self.iterations))

    def update_params(self, layer):

        if self.momentum:

            if not hasattr(layer, 'weight_momentums'):
                layer.weight_momentums = np.zeros_like(layer.weights)
                layer.bias_momentums = np.zeros_like(layer.biases)

            weight_updates = (
                self.momentum * layer.weight_momentums
                - self.current_learning_rate * layer.dweights
            )

            layer.weight_momentums = weight_updates

            bias_updates = (
                self.momentum * layer.bias_momentums
                - self.current_learning_rate * layer.dbiases
            )

            layer.bias_momentums = bias_updates

        else:
            weight_updates = -self.current_learning_rate * layer.dweights
            bias_updates = -self.current_learning_rate * layer.dbiases

        layer.weights += weight_updates
        layer.biases += bias_updates

    def post_update_params(self):
       self.iterations+=1 


# ==========================================
# CONFIGURATION
# ==========================================

np.random.seed(42)

X, y = spiral_data(1024, classes=3)
print (X)
print (len(X))
n = len(X)
batch_size = 64
n_batches = n // batch_size

epochs = 200

decay_per_epoch = 0.02

tuning_seeds = [10, 20]


methods = ["RR", "SGD", "GD"]

# Same number of learning rate candidates for all methods
learning_rates = {
    "RR":  [0.01, 0.03, 0.1, 0.3, 0.8, 1.5],
    "SGD": [0.01, 0.03, 0.1, 0.3, 0.8, 1.5],
    "GD":  [0.1, 0.3, 0.8, 1.5, 3.0, 5.0]
}

# plot original dataset

plt.figure(figsize=(6, 6))

plt.scatter(
    X[:, 0],
    X[:, 1],
    c=y,
    cmap="brg",
    s=5
)

plt.title("Original dataset")
plt.show()


def train(method, learning_rate, seed):

    np.random.seed(seed)

    rng = np.random.default_rng(seed + 10000)

    dense1 = Layer_Dense(2, 64)
    activation1 = Activation_ReLU()
    dense2 = Layer_Dense(64, 3)

    loss_activation = Activation_Softmax_Loss_CategoricalCrossentropy()
    
    # Adjust decay to the number of updates per epoch
    if method == "GD":

        decay = decay_per_epoch

    else:

        decay = decay_per_epoch / n_batches

    optimizer = Optimizer_SGD(
        learning_rate=learning_rate,
        decay=decay,
        momentum=0.0
    )

    loss_history = []
    accuracy_history = []

    # ==========================================
    # INITIAL LOSS AND ACCURACY
    # ==========================================

    dense1.forward(X)
    activation1.forward(dense1.output)
    dense2.forward(activation1.output)

    loss = loss_activation.forward(dense2.output, y)

    predictions = np.argmax(
        loss_activation.output, axis=1
    )

    accuracy = np.mean(predictions == y)

    loss_history.append(loss)
    accuracy_history.append(accuracy)

    for epoch in range(epochs):

        if method == "RR":

            permutation = rng.permutation(n)

            batches = permutation.reshape(
                n_batches, batch_size
            )

        elif method == "SGD":

            batches = rng.integers(
                0,
                n,
                size=(n_batches, batch_size)
            )


        elif method == "GD":

            batches = [np.arange(n)]

        for batch in batches:

            X_batch = X[batch]
            y_batch = y[batch]

            # Forward pass
            dense1.forward(X_batch)

            activation1.forward(dense1.output)

            dense2.forward(activation1.output)

            loss_activation.forward(
                dense2.output, y_batch
            )

            # Backward pass
            loss_activation.backward(
                loss_activation.output, y_batch
            )

            dense2.backward(
                loss_activation.dinputs
            )

            activation1.backward(
                dense2.dinputs
            )

            dense1.backward(
                activation1.dinputs
            )

            # Parameter update
            optimizer.pre_update_params()

            optimizer.update_params(dense1)
            optimizer.update_params(dense2)

            optimizer.post_update_params()

        #evaluation after every epoch

        dense1.forward(X)

        activation1.forward(dense1.output)

        dense2.forward(activation1.output)

        loss = loss_activation.forward(
            dense2.output, y
        )

        predictions = np.argmax(
            loss_activation.output, axis=1
        )

        accuracy = np.mean(predictions == y)

        # Detect numerical instability

        loss_history.append(loss)
        accuracy_history.append(accuracy)
    X_validate, Y_validate= spiral_data(1000, 3)
    dense1.forward(X_validate)
    activation1.forward(dense1.output)
    dense2.forward(activation1.output)
    predictions= np.argmax(dense2.output, axis=1)
    ##printing the predicted colors
    plt.scatter(X_validate[:,0],X_validate[:,1], c=predictions, cmap="brg")
    plt.title(f"Evaluation of Method {method} on test data")
    accuracy = np.mean(predictions == Y_validate)
    print (f"Final accuracy:{accuracy} for {method}")
    
    plt.show()

    return (
        np.array(loss_history),
        np.array(accuracy_history)
    )

    

best_learning_rates = {}
best_learning_rates["RR"]= 1.5
best_learning_rates["SGD"]= 1.5
best_learning_rates["GD"]= 5

results = {}

for method in methods:

    all_losses = []
    all_accuracies = []

    lr = best_learning_rates[method]

    print(f"\nTraining {method} with learning rate {lr}")

    seed = 45
    
    loss, accuracy = train(
        method,
        lr,
        seed
    )

    if not np.all(np.isfinite(loss)):
        raise RuntimeError(
            f"{method} diverged for seed {seed}"
        )

    all_losses.append(loss)
    all_accuracies.append(accuracy)

    print(
        f"{method} | "
        f"Seed: {seed} | "
        f"Final loss: {loss[-1]:.6f} | "
        f"Final accuracy: {accuracy[-1]:.4f}"
    )

    all_losses = np.array(all_losses)
    all_accuracies = np.array(all_accuracies)

    results[method] = {

        "mean_loss": np.mean(
            all_losses, axis=0
        ),

        "std_loss": np.std(
            all_losses, axis=0
        ),

        "mean_accuracy": np.mean(
            all_accuracies, axis=0
        ),

        "std_accuracy": np.std(
            all_accuracies, axis=0
        )
    }

gradient_evaluations = (
    np.arange(epochs + 1) * n
)

colors = {
    "RR": "green",
    "SGD": "red",
    "GD": "blue"
}

labels = {
    "RR": "Random Reshuffling",
    "SGD": "Stochastic Gradient Descent",
    "GD": "Gradient Descent"
}


# ==========================================
# LOSS AND ACCURACY PLOTS
# ==========================================

fig, axes = plt.subplots(
    1, 2, figsize=(15, 6)
)

for method in methods:

    mean_loss = results[method]["mean_loss"]
    std_loss = results[method]["std_loss"]

    mean_accuracy = results[method]["mean_accuracy"]
    std_accuracy = results[method]["std_accuracy"]

    # ======================================
    # LOSS
    # ======================================

    axes[0].plot(
        gradient_evaluations,
        mean_loss,
        color=colors[method],
        label=labels[method],
        linewidth=2
    )

    axes[0].fill_between(
        gradient_evaluations,
        np.maximum(mean_loss - std_loss, 1e-8),
        mean_loss + std_loss,
        color=colors[method],
        alpha=0.15
    )

    # ======================================
    # ACCURACY
    # ======================================

    axes[1].plot(
        gradient_evaluations,
        mean_accuracy,
        color=colors[method],
        label=labels[method],
        linewidth=2
    )

    axes[1].fill_between(
        gradient_evaluations,
        np.maximum(mean_accuracy - std_accuracy, 0),
        np.minimum(mean_accuracy + std_accuracy, 1),
        color=colors[method],
        alpha=0.15
    )


# Logarithmic loss scale
axes[0].set_yscale("log")

axes[0].set_xlabel("Individual gradient evaluations")
axes[0].set_ylabel("Mean cross-entropy loss")
axes[0].set_title("Convergence comparison")
axes[0].legend()
axes[0].grid(alpha=0.3, which="both")


# Accuracy plot
axes[1].set_xlabel("Individual gradient evaluations")
axes[1].set_ylabel("Mean accuracy")
axes[1].set_title("Accuracy comparison")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.show()


# ==========================================
# FINAL RESULTS
# ==========================================

print("\n========== FINAL RESULTS ==========")

for method in methods:

    mean_loss = results[method]["mean_loss"][-1]

    mean_accuracy = results[method]["mean_accuracy"][-1]

    print(f"\n{labels[method]}")

    print(
        f"Final loss: "
        f"{mean_loss:.6f}"
    )

    print(
        f"Final accuracy: "
        f"{100 * mean_accuracy:.2f}% "
    )
"""

dense1= Layer_Dense(2,64)
activation1= Activation_ReLU()
dense2= Layer_Dense(64,3)
loss_activation= Activation_Softmax_Loss_CategoricalCrossentropy()
optimizer= Optimizer_SGD(learning_rate=0.05 ,decay=0.0, momentum=0.0)

for epoch in range(1000):

    # Generate a new random permutation for each epoch
    permutation = np.random.permutation(len(X))

    for per in permutation:

        # Select one training sample and its label
        X_per = X[per:per+1]
        y_per = y[per:per+1]

        # Forward pass
        dense1.forward(X_per)
        activation1.forward(dense1.output)
        dense2.forward(activation1.output)
        loss = loss_activation.forward(dense2.output, y_per)

        # Backward pass
        loss_activation.backward(loss_activation.output, y_per)
        dense2.backward(loss_activation.dinputs)
        activation1.backward(dense2.dinputs)
        dense1.backward(activation1.dinputs)

        # Parameter update
        optimizer.pre_update_params()
        optimizer.update_params(dense1)
        optimizer.update_params(dense2)
        optimizer.post_update_params()

    # Evaluate the model on the entire dataset
    if epoch % 100 == 0:

        dense1.forward(X)
        activation1.forward(dense1.output)
        dense2.forward(activation1.output)

        loss = loss_activation.forward(dense2.output, y)

        predictions = np.argmax(loss_activation.output, axis=1)
        accuracy = np.mean(predictions == y)

        print(f'Epoch: {epoch}, Accuracy: {accuracy:.4f}, Loss: {loss:.4f}')


dense1= Layer_Dense(2,64)
activation1= Activation_ReLU()
dense2= Layer_Dense(64,3)
loss_activation= Activation_Softmax_Loss_CategoricalCrossentropy()
optimizer= Optimizer_SGD(learning_rate=0.8 ,decay=1e-3, momentum=0.9)

for tester in range(10):
    X,y= spiral_data(100, classes=3)
    for epoch in range(6000):

        dense1.forward(X)
        activation1.forward(dense1.output)
        dense2.forward(activation1.output)
        loss = loss_activation.forward(dense2.output,y)
        predictions= np.argmax(loss_activation.output, axis=1)
        if len(y.shape)==2:
            y=np.argmax(y,axis=1)
        accuracy= np.mean(predictions==y)
        if not epoch %100:
            print (f'epoch round {tester}={epoch},' + f'acc: {accuracy}' + f'loss: {loss}')

        #Backward pass
        loss_activation.backward(loss_activation.output, y)
        dense2.backward(loss_activation.dinputs)
        activation1.backward(dense2.dinputs)
        dense1.backward(activation1.dinputs)
        optimizer.pre_update_params()
        optimizer.update_params(dense1)
        optimizer.update_params(dense2)
        optimizer.post_update_params()


X,y= spiral_data(100, classes=3)
X_loss= np.arange(0,10001)
##predicting the colors with the trained model
dense1.forward(X)
activation1.forward(dense1.output)
dense2.forward(activation1.output)
predictions= np.argmax(dense2.output, axis=1)
##printing the predicted colors
plt.scatter(X[:,0],X[:,1], c=predictions, cmap="brg")
accuracy = np.mean(predictions == y)
print (f"Final accuracy:{accuracy}")
plt.show()

"""
