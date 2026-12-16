
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import os
from pathlib import Path

from neural_network import NeuralNetwork
from evaluation import evaluate_model


dataset = load_breast_cancer()

X = dataset.data
y = (dataset.target == 0).astype(int).reshape(-1, 1)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

mean = np.mean(X_train, axis=0)
std = np.std(X_train, axis=0)
std = np.where(std == 0, 1, std)

X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

np.random.seed(42)
model = NeuralNetwork(30, 16, 1)

losses = model.train(
    X_train,
    y_train,
    epochs=1000,
    learning_rate=0.1
)

print("\nTraining completed!")
print("Initial loss:", losses[0])
print("Final loss:", losses[-1])



plt.plot(losses)
plt.xlabel("Epochs")
plt.ylabel("Binary Cross-Entropy Loss")
plt.title("Training Loss vs Epochs")
plt.grid(True)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"

RESULTS_DIR.mkdir(exist_ok=True)

plt.savefig(RESULTS_DIR / "loss_curve.png")

plt.show()



test_predictions = model.forward(X_test)
predicted_labels = (test_predictions >= 0.5).astype(int)

confusion_matrix, accuracy, precision, recall, f1_score = evaluate_model(
    y_test,
    predicted_labels
)

print("\nConfusion Matrix:")
print(confusion_matrix)

print("\nEvaluation Metrics:")
print("Accuracy:", accuracy * 100, "%")
print("Precision:", precision * 100, "%")
print("Recall:", recall * 100, "%")
print("F1-score:", f1_score * 100, "%")
