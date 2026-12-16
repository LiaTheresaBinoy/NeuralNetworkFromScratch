
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from neural_network import NeuralNetwork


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


learning_rates = [0.001, 0.1, 10.0]
all_losses = {}

for lr in learning_rates:
    print(f"\nTraining with learning rate: {lr}")

    np.random.seed(42)
    model = NeuralNetwork(30, 16, 1)

    losses = model.train(
        X_train,
        y_train,
        epochs=1000,
        learning_rate=lr
    )

    all_losses[lr] = losses

    print("Initial loss:", losses[0])
    print("Final loss:", losses[-1])



plt.figure(figsize=(10, 6))

for lr, losses in all_losses.items():
    losses = np.array(losses)

    # Keep only valid loss values
    valid_losses = losses[np.isfinite(losses)]

    plt.plot(
        np.arange(1, len(valid_losses) + 1),
        valid_losses,
        label=f"Learning rate = {lr}"
    )

plt.xlabel("Epochs")
plt.ylabel("Binary Cross-Entropy Loss")
plt.title("Effect of Learning Rate on Training")
plt.legend()
plt.grid(True)

RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

plot_path = RESULTS_DIR / "learning_rate_comparison.png"
plt.savefig(plot_path, dpi=300, bbox_inches="tight")

print(f"\nPlot saved successfully at: {plot_path}")

plt.show()
