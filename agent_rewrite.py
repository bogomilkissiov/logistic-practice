import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import warnings

# Suppress sklearn warnings about penalty deprecation in 1.8
warnings.filterwarnings('ignore', category=FutureWarning)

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
y_series = raw_data['mpg']

# Convert mpg to binary (1 if above median, else 0) for logistic classification
y = (y_series > y_series.median()).astype(int).to_numpy()

# Split the numerical columns from the one-hot columns
numeric_cols = [col for col in X_raw.columns if not col.startswith('origin_')]

# Standardize only the numeric columns using scikit-learn
scaler = StandardScaler()
X_raw[numeric_cols] = scaler.fit_transform(X_raw[numeric_cols])

# Convert features to NumPy matrix
X = X_raw.to_numpy()

# Performing bias trick on X
X = np.insert(X, X.shape[1], 1, axis=1)

########################
# PERFORMANCE ANALYSIS #
########################

# Cross Validation using scikit-learn
kf = KFold(n_splits=5, shuffle=True, random_state=42)
accuracies = []
lam = 0.1

for fold, (train_idx, test_idx) in enumerate(kf.split(X)):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    
    # Train using scikit-learn's LogisticRegression for maximum efficiency
    C_val = 1.0 / (2 * len(y_train) * lam)
    
    # Using lbfgs solver and fit_intercept=False because X already contains the bias trick (the 1s column)
    model = LogisticRegression(penalty='l2', C=C_val, fit_intercept=False, solver='lbfgs', max_iter=2000)
    model.fit(X_train, y_train)
    
    # Predict directly using scikit-learn
    y_pred = model.predict(X_test)
    
    # Calculate accuracy
    acc = accuracy_score(y_test, y_pred)
    accuracies.append(acc)
    print(f"Fold {fold+1} Accuracy: {acc:.4f}")

print(f"\nAverage 5-Fold CV Accuracy: {np.mean(accuracies):.4f}")


#################
# VISUALIZATION #
#################
print("\nGenerating final decision boundary PNG...")

# Train on the full dataset to get the best separator
C_full = 1.0 / (2 * len(y) * lam)
full_model = LogisticRegression(penalty='l2', C=C_full, fit_intercept=False, solver='lbfgs', max_iter=2000)
full_model.fit(X, y)

# Extract weights and bias (bias is the last column since we manually added a column of 1s)
final_theta = full_model.coef_[0]
weights = final_theta[:-1]
bias = final_theta[-1]

# Extract features (excluding the bias term at the end)
X_features = X[:, :-1]

# Apply PCA using Scikit-Learn
pca = PCA(n_components=2)
X_projected = pca.fit_transform(X_features)
V_top2 = pca.components_.T
mean_X = pca.mean_

# Plot the 2D Decision Boundary
fig, ax = plt.subplots(figsize=(8, 6))
scatter = ax.scatter(X_projected[:, 0], X_projected[:, 1], c=y, cmap='bwr', alpha=0.7, edgecolors='k')

x1_min, x1_max = X_projected[:, 0].min() - 1, X_projected[:, 0].max() + 1
x2_min, x2_max = X_projected[:, 1].min() - 1, X_projected[:, 1].max() + 1
ax.set_xlim(x1_min, x1_max)
ax.set_ylim(x2_min, x2_max)
ax.set_xlabel('PC1')
ax.set_ylabel('PC2')
ax.set_title('Final Logistic Decision Boundary')

# Calculate the boundary line in PCA space
theta_pca = np.dot(weights, V_top2)
theta_0_pca = bias + np.dot(weights, mean_X)

x1_vals = np.linspace(x1_min, x1_max, 100)
t1, t2 = theta_pca

if t2 != 0:
    x2_vals = -(t1 * x1_vals + theta_0_pca) / t2
    ax.plot(x1_vals, x2_vals, color='black', lw=2, label='Decision Boundary')
else:
    x1_const = -theta_0_pca / t1
    ax.plot([x1_const, x1_const], [x2_min, x2_max], color='black', lw=2, label='Decision Boundary')

ax.legend()
plt.savefig('rewrite_boundary.png', dpi=150)
plt.close(fig)

print("Saved decision boundary to rewrite_boundary.png!")
