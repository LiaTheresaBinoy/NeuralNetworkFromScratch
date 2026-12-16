# Neural Network From Scratch

A two-layer neural network implemented from scratch using Python and NumPy for binary classification.

This project demonstrates the fundamental concepts behind neural networks, including weight initialisation, forward propagation, loss computation, backpropagation, and gradient descent.

The model is trained on the **Breast Cancer Wisconsin dataset** to classify tumours as malignant or benign.

## Project Objectives

- Implement a neural network without using deep learning frameworks.
- Understand the mathematical operations involved in neural network training.
- Experiment with different learning rates and observe their effects on training.
- Evaluate model performance using standard classification metrics.

## Dataset

The project uses the **Breast Cancer Wisconsin (Diagnostic) Dataset**, loaded using `sklearn.datasets`.

- Total samples: 569
- Input features: 30
- Classification classes: Malignant and Benign
- Training samples: 455
- Testing samples: 114

### Data Preprocessing

1. **Label conversion:** Labels were converted so that malignant = 1 and benign = 0.
2. **Train-test split:** The dataset was divided into 80% training data and 20% testing data using stratified sampling.
3. **Feature standardisation:** Features were standardised using the mean and standard deviation calculated from the training data.

The same training mean and standard deviation were applied to the test data to prevent data leakage.

The dataset was split using a fixed random state to ensure reproducibility.



## Neural Network Architecture

The model consists of two layers:

**Architecture: 30 → 16 → 1**

| Layer   | Neurons | Activation Function |
|---------|---------|---------------------|
| Input   | 30      | None                |
| Hidden  | 16      | ReLU                |
| Output  | 1       | Sigmoid             |

### Activation Functions

- ReLU: Used in the hidden layer. It returns the input if positive and zero     otherwise.
- Sigmoid: Used in the output layer. It converts the output into a value between 0 and 1, representing the predicted probability of malignancy.

### Parameter Initialisation

- Weights were initialised using random values with appropriate scaling.
- Biases were initialised to zero.
- He initialisation was used for the hidden layer, while Xavier-style scaling was used for the output layer.




## Matrix Dimensions and Data Flow

The network uses the following dimensions:

- `m = 455`: Number of training samples
- `n = 30`:  Number of input features
- `h = 16`:  Number of hidden neurons
- `o = 1`:   Number of output neurons

### 1. Forward Propagation

Forward propagation passes the input data through the network to generate predictions.

|       Operation        |        Matrix       |   Shape   |
|------------------------|---------------------|-----------|
| Input data             | X                   | (455, 30) |
| First-layer weights    | W1                  | (30, 16)  |
| First-layer bias       | b1                  | (1, 16)   |
| First linear output    | Z1 = X · W1 + b1    | (455, 16) |
| Hidden activation      | A1 = ReLU(Z1)       | (455, 16) |
| Second-layer weights   | W2                  | (16, 1)   |
| Second-layer bias      | b2                  | (1, 1)    |
| Second linear output   | Z2 = A1 · W2 + b2   | (455, 1)  |
| Final prediction       | A2 = Sigmoid(Z2)    | (455, 1)  |

### 2. Loss Calculation

Binary Cross-Entropy (BCE) is used to measure the difference between the actual labels and predicted probabilities.


$$
L = -\frac{1}{m}\sum_{i=1}^{m}
\left[y_i\log(a_i)+(1-y_i)\log(1-a_i)\right]
$$


Where:
- `y` represents the actual labels.
- `a` represents the predicted probabilities.
- `m` represents the number of training samples.

### 3. Backpropagation

Backpropagation calculates gradients to determine how the weights and biases should be adjusted to reduce the loss.

|          Operation            |         Matrix        |   Shape   |
|-------------------------------|-----------------------|-----------|
| Output gradient               | dZ2 = A2 - y          | (455, 1)  |
| Second-layer weight gradient  | dW2 = A1.T · dZ2 / m  | (16, 1)   |
| Second-layer bias gradient    | db2                   | (1, 1)    |
| Hidden activation gradient    | dA1 = dZ2 · W2.T      | (455, 16) |
| Hidden layer gradient         | dZ1                   | (455, 16) |
| First-layer weight gradient   | dW1 = X.T · dZ1 / m   | (30, 16)  |
| First-layer bias gradient     | db1                   | (1, 16)   |

The gradients are calculated using the chain rule and the derivatives of the activation functions.

### 4. Parameter Updates

Gradient descent updates the weights and biases using:


$$
\theta_{\text{new}} = \theta_{\text{old}} - \alpha \cdot \nabla L
$$


Where:
- `θ` represents a weight or bias.
- `α` represents the learning rate.
- `∇L` represents the corresponding gradient.

The process of forward propagation, loss calculation, backpropagation, and parameter updates is repeated during training.

## Training Process

The neural network was trained using full-batch gradient descent.

During each epoch, the following steps were performed:

1. Forward propagation to generate predictions.
2. Binary cross-entropy loss calculation.
3. Backpropagation to calculate gradients.
4. Gradient descent to update weights and biases.

The model was trained for 1000 epochs using a learning rate of `0.1`.

The training loss was recorded at each epoch and visualised using Matplotlib.

## Learning Rate Experiment

Three learning rates were tested to study their effect on training:

- `0.001`
- `0.1`
- `10.0`

All experiments used the same initial weights and biases to ensure a fair comparison.

### Observations

| Learning Rate | Final Loss |      Observation      |
|---------------|-----------:|-----------------------|
| 0.001         | 0.2945     | Slow convergence      |
| 0.1           | 0.0320     | Effective convergence |
| 10.0          | NaN        | Training diverged     |

### Conclusion

- A learning rate of `0.001` resulted in slow learning and a higher final loss within 1000 epochs.
- A learning rate of `0.1` provided effective convergence and the lowest finite final loss.
- A learning rate of `10.0` caused excessively large parameter updates, leading to instability and divergence.

Among the three tested learning rates, `0.1` performed best in this experiment.



## Results and Evaluation

### Training Loss

The model's training loss decreased from approximately `1.0895` to `0.0320` over 1000 epochs, indicating that the network successfully learned patterns from the training data.

![Training Loss Curve](results/loss_curve.png)

### Learning Rate Comparison

The experiment demonstrates how different learning rates affect the convergence and stability of training.

![Learning Rate Comparison](results/learning_rate_comparison.png)

### Test Set Performance

The trained model was evaluated on 114 unseen test samples.

**Confusion Matrix**

|                   | Predicted Benign | Predicted Malignant |
|-------------------|-----------------:|--------------------:|
| Actual Benign     | 72               | 0                   |
| Actual Malignant  | 1                | 41                  |

**Evaluation Metrics**

|   Metric   |  Score  |
|------------|--------:|
| Accuracy   | 99.12%  |
| Precision  | 100.00% |
| Recall     | 97.62%  |
| F1-score   |  98.80% |

The model correctly classified 113 out of 114 test samples.

It achieved 100% precision and 97.62% recall on the test set, with one malignant case incorrectly classified as benign.


## Project Structure

```text
NeuralNetworkFromScratch/
│
├── src/
│   ├── train.py
│   ├── neural_network.py
│   └── evaluation.py
│
├── experiments/
│   └── learning_rate_experiment.py
│
├── results/
│   ├── loss_curve.png
│   └── learning_rate_comparison.png
│
├── README.md
└── requirements.txt
```

## Technologies Used

- **Python** – Core programming language
- **NumPy** – Matrix operations and numerical computations
- **Matplotlib** – Visualisation of training results
- **Scikit-learn** – Dataset loading and train-test splitting

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/LiaTheresaBinoy/NeuralNetworkFromScratch.git
cd NeuralNetworkFromScratch
```

### 2. Create and activate a virtual environment

**Windows:**

```powershell
py -m venv venv
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the neural network

```bash
python src/train.py
```

### 5. Run the learning-rate experiment

```bash
python experiments/learning_rate_experiment.py
```

## Key Learning Outcomes

Through this project, I explored the mathematical foundations of neural networks and implemented the complete training process without relying on deep learning frameworks.

The project strengthened my understanding of matrix operations, activation functions, gradient computation, optimisation, and model evaluation.


## Use of Coding Agents

**Coding Agent:** ChatGPT (OpenAI)

ChatGPT was used for coding, debugging assistance,conceptual explanations, and project documentation.

The implementation was reviewed and studied to understand the underlying mathematical operations and the functionality of each component.