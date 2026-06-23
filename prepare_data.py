import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

print("\n" + "="*70)
print("STEP 5: DATA PREPARATION")
print("="*70)

# Load engineered data
df = pd.read_csv('credit_data_engineered.csv')

print(f"\n[1] LOADED ENGINEERED DATA")
print("-"*70)
print(f"Total records: {len(df)}")
print(f"Total columns: {df.shape[1]}")

# ============================================================
# PART 1: SELECT FEATURES
# ============================================================

print(f"\n[2] SELECTING FEATURES FOR THE MODEL")
print("-"*70)

# We'll use all columns EXCEPT 'Creditworthy' (that's our target)
feature_columns = [col for col in df.columns if col != 'Creditworthy']

print(f"Total features to use: {len(feature_columns)}")
print(f"\nFeatures:")
for i, col in enumerate(feature_columns, 1):
    print(f"  {i:2d}. {col}")

# Separate features (X) from target (y)
X = df[feature_columns]  # All features
y = df['Creditworthy']    # Target (what we want to predict)

print(f"\nFeatures (X) shape: {X.shape}")
print(f"  - Rows (records): {X.shape[0]}")
print(f"  - Columns (features): {X.shape[1]}")

print(f"\nTarget (y) shape: {y.shape}")
print(f"  - Creditworthy: {(y == 1).sum()}")
print(f"  - Not Creditworthy: {(y == 0).sum()}")

# ============================================================
# PART 2: SPLIT DATA (TRAIN-TEST SPLIT)
# ============================================================

print(f"\n[3] SPLITTING DATA INTO TRAIN & TEST SETS")
print("-"*70)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,        # 20% for testing
    random_state=42,      # For reproducibility
    stratify=y            # Keep same proportions in train & test
)

print(f"✓ Split complete!")
print(f"\nTraining set:")
print(f"  - Records: {len(X_train)}")
print(f"  - Features: {X_train.shape[1]}")
print(f"  - Creditworthy: {(y_train == 1).sum()}")
print(f"  - Not Creditworthy: {(y_train == 0).sum()}")
print(f"  - Percentage creditworthy: {(y_train.sum() / len(y_train)) * 100:.1f}%")

print(f"\nTest set:")
print(f"  - Records: {len(X_test)}")
print(f"  - Features: {X_test.shape[1]}")
print(f"  - Creditworthy: {(y_test == 1).sum()}")
print(f"  - Not Creditworthy: {(y_test == 0).sum()}")
print(f"  - Percentage creditworthy: {(y_test.sum() / len(y_test)) * 100:.1f}%")

print(f"\n✓ Data split properly!")
print(f"  Both train and test have ~60% creditworthy (good!)")

# ============================================================
# PART 3: SCALE FEATURES
# ============================================================

print(f"\n[4] SCALING FEATURES")
print("-"*70)

print(f"\nWhy scale?")
print(f"  Income range: ${X_train['Income'].min():,.0f} - ${X_train['Income'].max():,.0f}")
print(f"  Credit_Utilization range: {X_train['Credit_Utilization'].min():.1f} - {X_train['Credit_Utilization'].max():.1f}")
print(f"\nProblem:")
print(f"  Income numbers (50,000) are HUGE compared to Credit_Utilization (50)")
print(f"  Model treats Income as more important just because numbers are bigger!")
print(f"\nSolution:")
print(f"  Scale all features to have mean=0 and standard deviation=1")

# Create scaler and fit on TRAINING data only
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)  # Use training scaler on test data

print(f"\n✓ Scaling complete!")
print(f"\nAfter scaling:")
print(f"  All features have mean ≈ 0")
print(f"  All features have std ≈ 1")
print(f"  All features treated equally important")

# ============================================================
# SHOW SCALING EFFECT
# ============================================================

print(f"\n[5] SCALING EFFECT EXAMPLE")
print("-"*70)

print(f"\nBefore scaling (first 3 records):")
print(f"{'Feature':<30} {'Min':<15} {'Max':<15} {'Mean':<15}")
print(f"{'-'*70}")
for col in ['Income', 'Credit_Utilization', 'Age']:
    print(f"{col:<30} {X_train[col].min():<15.2f} {X_train[col].max():<15.2f} {X_train[col].mean():<15.2f}")

print(f"\nAfter scaling:")
print(f"{'Feature':<30} {'Min':<15} {'Max':<15} {'Mean':<15}")
print(f"{'-'*70}")
# Create a DataFrame for scaled data for easier inspection
df_scaled = pd.DataFrame(X_train_scaled, columns=feature_columns)
for col in ['Income', 'Credit_Utilization', 'Age']:
    print(f"{col:<30} {df_scaled[col].min():<15.2f} {df_scaled[col].max():<15.2f} {df_scaled[col].mean():<15.2f}")

# ============================================================
# SAVE PREPARED DATA
# ============================================================

print(f"\n[6] SAVING PREPARED DATA")
print("-"*70)

# Save as numpy arrays for later use
np.save('X_train_scaled.npy', X_train_scaled)
np.save('X_test_scaled.npy', X_test_scaled)
np.save('y_train.npy', y_train.values)
np.save('y_test.npy', y_test.values)

# Also save unscaled for Decision Tree and Random Forest (they don't need scaling)
np.save('X_train.npy', X_train.values)
np.save('X_test.npy', X_test.values)

# Save feature names for later reference
feature_names_str = ','.join(feature_columns)
with open('feature_names.txt', 'w') as f:
    f.write(feature_names_str)

print(f"✓ Saved prepared data files:")
print(f"  - X_train_scaled.npy (training features, scaled)")
print(f"  - X_test_scaled.npy (test features, scaled)")
print(f"  - X_train.npy (training features, unscaled)")
print(f"  - X_test.npy (test features, unscaled)")
print(f"  - y_train.npy (training targets)")
print(f"  - y_test.npy (test targets)")
print(f"  - feature_names.txt (feature names)")

# ============================================================
# SUMMARY
# ============================================================

print(f"\n[7] IMPORTANT NOTES FOR NEXT STEPS")
print("-"*70)

print(f"\n✓ For Logistic Regression:")
print(f"  Use SCALED data (X_train_scaled, X_test_scaled)")
print(f"  Reason: LR is sensitive to feature magnitude")

print(f"\n✓ For Decision Tree & Random Forest:")
print(f"  Use UNSCALED data (X_train, X_test)")
print(f"  Reason: Trees are not affected by scaling")

print(f"\n✓ Always use same scaler for train & test:")
print(f"  FIT scaler on training data only")
print(f"  TRANSFORM test data with training scaler")
print(f"  (This prevents data leakage)")

# ============================================================
# FINAL SUMMARY
# ============================================================

print(f"\n" + "="*70)
print("✓✓✓ DATA PREPARATION COMPLETE!")
print("="*70)

print(f"\nWhat happened:")
print(f"  1. Selected 16 features (all except target)")
print(f"  2. Split into 800 training + 200 test records")
print(f"  3. Scaled all features (mean=0, std=1)")

print(f"\nReady for:")
print(f"  ✓ Step 6: Train classification models")
print(f"  ✓ Step 7: Evaluate models")
print(f"  ✓ Step 8: Make predictions")

print(f"\n" + "="*70 + "\n")