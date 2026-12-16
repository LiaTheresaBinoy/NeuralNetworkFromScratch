import numpy as np


class NeuralNetwork:
    def __init__(self, input_size, hidden_size, output_size):
        self.W1 = np.random.randn(input_size, hidden_size) * np.sqrt(2 / input_size)
        self.b1 = np.zeros((1, hidden_size))

        self.W2 = np.random.randn(hidden_size, output_size) * np.sqrt(2 / (hidden_size + output_size))
        self.b2 = np.zeros((1, output_size))

    def relu(self, Z):
        return np.maximum(0, Z)
    
    def sigmoid(self, Z):
        Z = np.clip(Z, -500, 500)
        return 1 / (1 + np.exp(-Z))
    
    def forward(self, X):
        self.Z1 = np.dot(X, self.W1) + self.b1
        self.A1 = self.relu(self.Z1)

        self.Z2 = np.dot(self.A1, self.W2) + self.b2
        self.A2 = self.sigmoid(self.Z2)

        return self.A2
    
    def compute_loss(self, y, y_pred):
        m = y.shape[0]

        y_pred = np.clip(y_pred, 1e-8, 1 - 1e-8)

        loss = -np.sum(
            y * np.log(y_pred) + (1 - y) * np.log(1 - y_pred)
        ) / m

        return loss
    
    def backward(self, X, y):
        m = X.shape[0]

        # Output layer gradients
        dZ2 = self.A2 - y

        dW2 = np.dot(self.A1.T, dZ2) / m
        db2 = np.sum(dZ2, axis=0, keepdims=True) / m

        # Hidden layer gradients
        dA1 = np.dot(dZ2, self.W2.T)

        dZ1 = dA1 * (self.Z1 > 0)

        #inner layer gradients
        dW1 = np.dot(X.T, dZ1) / m
        db1 = np.sum(dZ1, axis=0, keepdims=True) / m

        return dW1, db1, dW2, db2

    def update_parameters(self, dW1, db1, dW2, db2, learning_rate):

        self.W1 -= learning_rate * dW1
        self.b1 -= learning_rate * db1

        self.W2 -= learning_rate * dW2
        self.b2 -= learning_rate * db2


    def train(self, X, y, epochs, learning_rate):
        losses = []

        for epoch in range(epochs):

            predictions = self.forward(X)

            loss = self.compute_loss(y, predictions)

            dW1, db1, dW2, db2 = self.backward(X, y)

            self.update_parameters(
                dW1, db1, dW2, db2, learning_rate
            )

            losses.append(loss)

            if (epoch + 1) % 100 == 0:
                print(f"Epoch {epoch + 1}, Loss: {loss:.4f}")

        return losses



from neural_network import NeuralNetwork

model = NeuralNetwork(30, 16, 1)

print("W1 shape:", model.W1.shape)
print("b1 shape:", model.b1.shape)
print("W2 shape:", model.W2.shape)
print("b2 shape:", model.b2.shape)