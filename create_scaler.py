import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib

X_train = np.load('X_train.npy')
X_train_scaled_original = np.load('X_train_scaled.npy')

scaler = StandardScaler()
scaler.fit(X_train)

X_train_scaled_new = scaler.transform(X_train)

if np.allclose(X_train_scaled_new, X_train_scaled_original, atol=1e-5):
    print("✓ SUCCESS: Recreated scaler matches the original scaling exactly.")
    joblib.dump(scaler, 'scaler.pkl')
    print("✓ Saved scaler.pkl")
else:
    print("✗ WARNING: Recreated scaler does NOT match original. Do not use it.")
    print("Max difference:", np.max(np.abs(X_train_scaled_new - X_train_scaled_original)))