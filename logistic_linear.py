# pyrefly: ignore [missing-import]
import numpy as np
# pyrefly: ignore [missing-import]
import matplotlib.pyplot as plt
import pandas as pd
import sklearn
from typing import Callable

###################
# DATA PROCESSING #
###################
raw_data = pd.read_table('auto-mpg.tsv')

# Drop the car_name column
raw_data = raw_data.drop(columns=['car_name'])

# Randomize the row order
raw_data = raw_data.sample(frac=1, random_state=42).reset_index(drop=True)

# One-hot encode the 'origin' column
raw_data = pd.get_dummies(raw_data, columns=['origin'], prefix='origin', dtype=int)

# Split features and labels using column names first, then convert to NumPy arrays
X_raw = raw_data.drop(columns=['mpg'])

# Split the numerical columns from the one-hot columns
X_numeric = X_raw.drop(columns=[col for col in X_raw.columns if col.startswith('origin_')])
X_one_hot = X_raw.filter(like='origin_')

# Standardize only the numeric columns
X_numeric_scaled = (X_numeric - X_numeric.mean()) / X_numeric.std()

# Reunite the standardized numeric columns with the one-hot columns
X_raw = pd.concat([X_numeric_scaled, X_one_hot], axis=1)

# Convert features to NumPy matrix and the target variable to a NumPy array
X = X_raw.to_numpy()
# Convert mpg to binary (1 if above median, else 0) for logistic classification
y = (raw_data['mpg'] > raw_data['mpg'].median()).astype(int).to_numpy()

# Performing bias trick on X
X = np.insert(X, X.shape[1], 1, axis=1)


####################
# GRADIENT DESCENT #
####################
def sigmoid(z : float) -> float:
    "Takes an input z and returns the sigmoid function value"
    return 1.0 / (1.0 + np.exp(-z))

def loss(X : np.ndarray, y : np.ndarray, theta : np.ndarray) -> float:
    "takes X, y, weights, and lambda and returns the value of the objective function"
    n = y.shape[0]
    z = X @ theta
    g = sigmoid(z)
    L_i = y * np.log(g) + (1 - y) * np.log(1 - g)
    return -(1/n) * np.sum(L_i)

def R(theta : np.ndarray) -> float:
    "takes in normal vector and outputs a regularizer value. Does not regularize bias term."
    # We assume the bias term is the last element in theta
    return np.linalg.norm(theta[:-1])**2

def objective(X : np.ndarray, y : np.ndarray, theta : np.ndarray, lam : float) -> float:
    return loss(X, y, theta) + lam * R(theta)

def grad_objective(X : np.ndarray, y : np.ndarray, theta : np.ndarray, lam : float) -> np.ndarray:
    "Takes in X, y, weights, and lambda to compute gradient of the objective function."
    n = y.shape[0]
    
    grad_loss = (1/n) * X.T @ (sigmoid(X @ theta) - y)

    grad_R = 2 * lam * theta
    grad_R[-1] = 0

    return grad_loss + grad_R

def grad_step(theta : np.ndarray, X : np.ndarray, y : np.ndarray, lam : float, alpha : float) -> tuple[np.ndarray, float]:
    """Takes weights, X, y, lam, learning rate, and returns weights 
    and objective after one step of gradient descent"""
    theta_new = theta - alpha * grad_objective(X, y, theta, lam)
    return theta_new, objective(X, y, theta_new, lam)

def grad_descent(X : np.ndarray, y : np.ndarray, lam : float, alpha : float, iterations : int, initial_theta : np.ndarray = None) -> tuple[np.ndarray, np.ndarray[float]]:
    """Takes X, y, lambda, learning rate, and max iterations, and returns a matrix of weights
    (row vectors) and array of objective values from each iteration of gradient descent."""
    # theta init
    if initial_theta is None:
        theta = np.zeros(X.shape[1])
    else:
        theta = np.array(initial_theta, dtype=float)

    # list to store objective values
    obj_values = [objective(X, y, theta, lam)]

    # list to store theta history
    theta_history = [theta]

    for i in range(iterations):
        theta_new, obj_new = grad_step(theta_history[-1], X, y, lam, alpha)
        theta_history.append(theta_new)
        obj_values.append(obj_new)

    return np.array(theta_history), np.array(obj_values)


########################
# PERFORMANCE ANALYSIS #
########################
theta, objectives = grad_descent(X, y, lam=0.1, alpha=0.01, iterations=10000)

# Cross Validation
from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score

kf = KFold(n_splits=5, shuffle=True, random_state=42)
accuracies = []

for fold, (train_idx, test_idx) in enumerate(kf.split(X)):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    
    # Train using our gradient descent algorithm
    # Using 2000 iterations is plenty for convergence
    theta_history, _ = grad_descent(X_train, y_train, lam=0.1, alpha=0.01, iterations=2000)
    
    # Extract the final weight vector (the last row in the history matrix)
    final_theta = theta_history[-1]
    
    # Predict probabilities (the bias trick is already in X, so we just do X_test @ final_theta)
    y_pred_probs = sigmoid(X_test @ final_theta)
    y_pred = (y_pred_probs >= 0.5).astype(int)
    
    # Calculate accuracy
    acc = accuracy_score(y_test, y_pred)
    accuracies.append(acc)
    print(f"Fold {fold+1} Accuracy: {acc:.4f}")

print(f"\nAverage 5-Fold CV Accuracy: {np.mean(accuracies):.4f}")


#################
# VISUALIZATION #
#################
import matplotlib.animation as animation
from mpl_toolkits.mplot3d import Axes3D

print("Generating animations. This might take a minute...")

# We run gradient descent with a bad initial theta for fewer iterations so the entire active path is captured
bad_initial_theta = np.array([5.0, -5.0, 3.0, -3.0, 2.0, -2.0, 4.0, -4.0, 1.0, -1.0])
theta_history, objectives = grad_descent(X, y, lam=0.1, alpha=0.01, iterations=1500, initial_theta=bad_initial_theta)

ani_step = 10 # Capture every 10th step for 150 active frames total
theta_history_ani = theta_history[::ani_step]
obj_values_ani = objectives[::ani_step]

# --- 1. 3D Plot of Gradient Descent Path ---
# Choose two parameter axes with the most variance across the history
variances = np.var(theta_history, axis=0)
top2_idx = np.argsort(variances)[-2:]
idx1, idx2 = top2_idx[1], top2_idx[0] # Highest and second highest variance

# Create a meshgrid for the surface
w1_vals = np.linspace(np.min(theta_history[:, idx1]) - 0.2, np.max(theta_history[:, idx1]) + 0.2, 30)
w2_vals = np.linspace(np.min(theta_history[:, idx2]) - 0.2, np.max(theta_history[:, idx2]) + 0.2, 30)
W1, W2 = np.meshgrid(w1_vals, w2_vals)
Z = np.zeros_like(W1)

# We evaluate the objective holding other weights constant at their final values
final_theta = theta_history[-1].copy()
for i in range(W1.shape[0]):
    for j in range(W1.shape[1]):
        temp_theta = final_theta.copy()
        temp_theta[idx1] = W1[i, j]
        temp_theta[idx2] = W2[i, j]
        Z[i, j] = objective(X, y, temp_theta, lam=0.1)

fig_3d = plt.figure(figsize=(10, 8))
ax_3d = fig_3d.add_subplot(111, projection='3d')
surf = ax_3d.plot_surface(W1, W2, Z, cmap='viridis', alpha=0.5, edgecolor='none')
ax_3d.set_xlabel(f'Weight Index {idx1}')
ax_3d.set_ylabel(f'Weight Index {idx2}')
ax_3d.set_zlabel('Objective Value')
ax_3d.set_title('Gradient Descent Path on Objective Surface')
ax_3d.view_init(elev=30, azim=120) # Rotate view to bring the convergence point forward

# The point that will move and the line tracing the path
point_3d, = ax_3d.plot([], [], [], 'ro', markersize=8)
line_3d, = ax_3d.plot([], [], [], 'r-', linewidth=2, alpha=0.8)

def init_3d():
    point_3d.set_data_3d([], [], [])
    line_3d.set_data_3d([], [], [])
    return point_3d, line_3d

def update_3d(frame):
    current_w1 = theta_history_ani[:frame+1, idx1]
    current_w2 = theta_history_ani[:frame+1, idx2]
    current_z = obj_values_ani[:frame+1]
    
    # Needs to be passed as sequences
    point_3d.set_data_3d([current_w1[-1]], [current_w2[-1]], [current_z[-1]])
    line_3d.set_data_3d(current_w1, current_w2, current_z)
    return point_3d, line_3d

ani_3d = animation.FuncAnimation(fig_3d, update_3d, frames=len(theta_history_ani), init_func=init_3d, blit=False)
print("Saving 3D animation to logistic_3d_path.gif...")
ani_3d.save('logistic_3d_path.gif', writer='pillow', fps=15)
plt.close(fig_3d)

# --- 2. 2D Plot of Decision Boundary Evolution ---
# First, center X (excluding the bias term at the end)
X_features = X[:, :-1]
mean_X = np.mean(X_features, axis=0)
X_centered = X_features - mean_X

cov_matrix = np.cov(X_centered, rowvar=False)
eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

# Sorting the eigenvalues/vectors
sorted_index = np.argsort(eigenvalues)[::-1]
eigenvectors = eigenvectors[:, sorted_index]
V_top2 = eigenvectors[:, :2]

# Project the centered data onto the first two principal components
X_projected = np.dot(X_centered, V_top2)

fig_2d, ax_2d = plt.subplots(figsize=(8, 6))
scatter = ax_2d.scatter(X_projected[:, 0], X_projected[:, 1], c=y, cmap='bwr', alpha=0.7, edgecolors='k')

x1_min, x1_max = X_projected[:, 0].min() - 1, X_projected[:, 0].max() + 1
x2_min, x2_max = X_projected[:, 1].min() - 1, X_projected[:, 1].max() + 1
ax_2d.set_xlim(x1_min, x1_max)
ax_2d.set_ylim(x2_min, x2_max)
ax_2d.set_xlabel('PC1')
ax_2d.set_ylabel('PC2')

line_2d, = ax_2d.plot([], [], color='black', lw=2, label='Decision Boundary')
ax_2d.legend()

x1_vals = np.linspace(x1_min, x1_max, 100)

def init_2d():
    line_2d.set_data([], [])
    return line_2d,

def update_2d(frame):
    current_theta = theta_history_ani[frame]
    weights = current_theta[:-1]
    bias = current_theta[-1]
    
    # Project weights onto PC1 and PC2
    theta_pca = np.dot(weights, V_top2)
    # Adjust bias to account for PCA mean-centering
    theta_0_pca = bias + np.dot(weights, mean_X)
    
    t1, t2 = theta_pca
    if t2 != 0:
        x2_vals = -(t1 * x1_vals + theta_0_pca) / t2
        line_2d.set_data(x1_vals, x2_vals)
    else:
        x1_const = -theta_0_pca / t1
        line_2d.set_data([x1_const, x1_const], [x2_min, x2_max])
        
    ax_2d.set_title(f'Logistic Boundary Evolution - Step {frame * ani_step}')
    return line_2d,

ani_2d = animation.FuncAnimation(fig_2d, update_2d, frames=len(theta_history_ani), init_func=init_2d, blit=True)
print("Saving 2D boundary animation to logistic_boundary_evolution.gif...")
ani_2d.save('logistic_boundary_evolution.gif', writer='pillow', fps=15)
plt.close(fig_2d)
print("Done saving animations!")
