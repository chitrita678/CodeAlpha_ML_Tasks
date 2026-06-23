import joblib
import numpy as np
from sklearn.metrics import accuracy_score

rf_model = joblib.load('random_forest_model.pkl')
lr_model = joblib.load('logistic_regression_model.pkl')
dt_model = joblib.load('decision_tree_model.pkl')
scaler = joblib.load('scaler.pkl')

X_test = np.load('X_test.npy')
X_test_scaled = np.load('X_test_scaled.npy')
y_test = np.load('y_test.npy')

print("Testing saved models on ORIGINAL test data\n")

rf_pred = rf_model.predict(X_test)
print("Random Forest accuracy:      ", accuracy_score(y_test, rf_pred))

dt_pred = dt_model.predict(X_test)
print("Decision Tree accuracy:      ", accuracy_score(y_test, dt_pred))

lr_pred = lr_model.predict(X_test_scaled)
print("Logistic Regression accuracy:", accuracy_score(y_test, lr_pred))

print("\n--- Checking our recreated scaler against the original saved scaled data ---")
X_test_scaled_ours = scaler.transform(X_test)
print("Max difference:", np.max(np.abs(X_test_scaled_ours - X_test_scaled)))

print("\nFirst 10 actual labels:   ", y_test[:10])
print("RF predicted on test:     ", rf_pred[:10])
print("DT predicted on test:     ", dt_pred[:10])