# Logistic Linear Classifier (LLC) with Regularized Gradient Descent

This repository implements a **Logistic Linear Classifier (LLC)** with regularized gradient descent from scratch, applying it to predict fuel efficiency class (above or below median MPG) using the `auto-mpg` dataset.

This project is a continuation of the `perceptron-practice` repository. Instead of using a pocket perceptron, this exploration focuses on the Logistic Linear Classifier, showcasing its objective function, optimization path, and decision boundary evolution.

---

## Reflection & Context

*   **Context**: This project is a continuation of the `perceptron-practice` repository uploaded last week.
*   **Methodology**: Instead of utilizing a Pocket Perceptron, this implementation explores its probabilistic cousin, the **Logistic Linear Classifier (LLC)**. 
*   **The Binary Label Trick**: The data processing pipeline from the perceptron model was reused, but with a critical label adjustment: the targets were updated to map $\{1, -1\}$ to $\{1, 0\}$. This mapping allows us to utilize the binary cross-entropy loss function, which simplifies the derivative algebra of the sigmoid activation function down to a beautifully clean gradient step.
*   **Collaboration**:
    *   The core logic and mathematical derivation for the regularized objective function and its gradient descent updates were designed by the author.
    *   Syntax implementation, optimization tweaks, $k$-fold cross-validation setup, and the script generating the 2D/3D animations were implemented with the assistance of the **Antigravity IDE agent**.

---

## Animations

Below are the training runs initialized with a bad starting boundary vector $\theta_{\text{initial}}$ to demonstrate how gradient descent actively navigates to the optimal solution. 

| 3D Path of Gradient Descent | 2D Decision Boundary Evolution (PC1 vs PC2) |
| :---: | :---: |
| ![3D Loss Path](logistic_3d_path.gif) | ![2D Boundary Evolution](logistic_boundary_evolution.gif) |
| *Traces the path of the two weights with the highest variance as they slide down the objective function surface toward the local minimum.* | *Shows the linear decision boundary projected onto the first two Principal Components (PCs) of the dataset as it converges on the data.* |

---

## Mathematical formulation

The Logistic Linear Classifier minimizes a regularized objective function combining the **binary cross-entropy loss** with an **$L_2$ regularization penalty** on the weights (excluding the bias).

### The Objective Function
The objective function $E(\theta)$ to minimize is defined as:

$$E(\theta) = L(X, y, \theta) + \lambda R(\theta)$$

Where:
* $L(X, y, \theta)$ is the mean Binary Cross-Entropy Loss over the $n$ samples.
* $g(z)$ is the logistic (sigmoid) activation function.
* $z^{(i)}$ is the linear combination of features for the $i$-th sample (utilizing the bias trick).
* $R(\theta)$ is the $L_2$ regularization term which penalizes feature weights but **ignores the bias term** ($\theta_{\text{bias}}$).
* $\lambda$ is the regularization strength parameter (set to $0.1$ by default).

**Binary Cross-Entropy Loss:**

$$L(X, y, \theta) = -\frac{1}{n} \sum_{i=1}^{n} \left[ y^{(i)} \log(g(z^{(i)})) + (1 - y^{(i)}) \log(1 - g(z^{(i)})) \right]$$

**Sigmoid Activation:**

$$g(z) = \frac{1}{1 + e^{-z}}$$

**Linear Combination (with bias trick):**

$$z^{(i)} = X^{(i)} \theta = \sum_{j=1}^{d-1} X^{(i)}_j \theta_j + \theta_{\text{bias}}$$

**$L_2$ Regularization:**

$$R(\theta) = \|\theta_{1:d-1}\|_2^2 = \sum_{j=1}^{d-1} \theta_j^2$$

### The Gradient
By utilizing the identity of the sigmoid derivative, $g'(z) = g(z)(1 - g(z))$, the gradient of the objective function with respect to the weights vector $\theta$ simplifies to a clean vectorized format:

$$\nabla_{\theta} E(\theta) = \frac{1}{n} X^T \left(g(X\theta) - y\right) + 2\lambda\tilde{\theta}$$

Where $\tilde{\theta}$ is equal to $\theta$ but with the last element (the bias weight) set to $0$ so that the bias is not regularized.

---

## Cross-Validation Performance

To evaluate the generalization performance of the classifier, we run a **5-Fold Cross-Validation** over the standardized dataset. Below are the results of the model trained for 2,000 iterations per fold:

| Fold | Validation Accuracy |
| :---: | :---: |
| **Fold 1** | 91.14% |
| **Fold 2** | 88.61% |
| **Fold 3** | 80.77% |
| **Fold 4** | 94.87% |
| **Fold 5** | 87.18% |
| **Average** | **88.51%** |

Given that the dataset is not linearly separable, an average classification accuracy of **88.51%** indicates that the logistic linear model represents a robust fit for this feature space.

---

## Agent Rewrite (Scikit-Learn Optimization)

The file `agent_rewrite.py` was completely rewritten by the Antigravity IDE agent to demonstrate how much more concise and efficient the program could be when leveraging the `scikit-learn` library. 

By replacing the manual batch gradient descent and data scaling with `scikit-learn`'s `LogisticRegression` (using the highly optimized L-BFGS solver) and `StandardScaler`, the code becomes significantly faster and simpler while maintaining the exact same classification accuracy. It also uses `scikit-learn`'s `PCA` implementation to efficiently project the final decision boundary. 

The output of this highly optimized script is `rewrite_boundary.png`, which showcases the static final decision boundary of the logistic classifier projected onto the first two principal components.

---

## Setup & Running

To run the program and generate these animations locally:

1. Create and activate a virtual environment:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```
2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the script:
   ```bash
   python logistic_linear.py
   ```
