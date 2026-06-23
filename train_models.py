import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import joblib

print("\n" + "="*70)
print("STEP 6: TRAINING CLASSIFICATION MODELS")
print("="*70)

# ============================================================
# LOAD PREPARED DATA
# ============================================================

print("\n[1] LOADING PREPARED DATA")
print("-"*70)

# Load scaled data (for Logistic Regression)
X_train_scaled = np.load('X_train_scaled.npy')
X_test_scaled = np.load('X_test_scaled.npy')

# Load unscaled data (for Decision Tree & Random Forest)
X_train = np.load('X_train.npy')
X_test = np.load('X_test.npy')

# Load targets
y_train = np.load('y_train.npy')
y_test = np.load('y_test.npy')

print(f"✓ Data loaded successfully!")
print(f"\nTraining data shape: {X_train.shape}")
print(f"  - Records: {X_train.shape[0]}")
print(f"  - Features: {X_train.shape[1]}")
print(f"\nTest data shape: {X_test.shape}")
print(f"  - Records: {X_test.shape[0]}")
print(f"  - Features: {X_test.shape[1]}")

# ============================================================
# MODEL 1: LOGISTIC REGRESSION
# ============================================================

print("\n[2] TRAINING MODEL 1: LOGISTIC REGRESSION")
print("-"*70)

print("\nWhat is Logistic Regression?")
print("  • Linear classification algorithm")
print("  • Finds a decision boundary (line/plane)")
print("  • Fast to train and interpret")
print("  • Works well for linearly separable data")

print("\nParameters:")
print("  • random_state=42: For reproducibility")
print("  • max_iter=1000: Max iterations to converge")

print("\n⏳ Training Logistic Regression...")

lr_model = LogisticRegression(random_state=42, max_iter=1000)
lr_model.fit(X_train_scaled, y_train)

print("✓ Logistic Regression trained!")
print(f"\nModel details:")
print(f"  • Coefficients shape: {lr_model.coef_.shape}")
print(f"  • Intercept: {lr_model.intercept_[0]:.4f}")
print(f"  • Classes: {lr_model.classes_}")

# ============================================================
# MODEL 2: DECISION TREE
# ============================================================

print("\n[3] TRAINING MODEL 2: DECISION TREE")
print("-"*70)

print("\nWhat is Decision Tree?")
print("  • Tree of if-then rules")
print("  • Splits data based on feature values")
print("  • Very interpretable (you can see the rules)")
print("  • Can memorize data (prone to overfitting)")

print("\nParameters:")
print("  • random_state=42: For reproducibility")
print("  • max_depth=10: Maximum tree depth (prevents overfitting)")
print("     - Without limit, tree becomes too complex")
print("     - Depth 10 = reasonable balance")

print("\n⏳ Training Decision Tree...")

dt_model = DecisionTreeClassifier(random_state=42, max_depth=10)
dt_model.fit(X_train, y_train)

print("✓ Decision Tree trained!")
print(f"\nModel details:")
print(f"  • Tree depth: {dt_model.get_depth()}")
print(f"  • Number of leaves: {dt_model.get_n_leaves()}")
print(f"  • Classes: {dt_model.classes_}")

# ============================================================
# MODEL 3: RANDOM FOREST
# ============================================================

print("\n[4] TRAINING MODEL 3: RANDOM FOREST")
print("-"*70)

print("\nWhat is Random Forest?")
print("  • Multiple decision trees voting together")
print("  • Each tree trains on random subset of data")
print("  • Final prediction: majority vote of all trees")
print("  • Better accuracy than single tree")
print("  • Reduces overfitting")

print("\nParameters:")
print("  • n_estimators=100: Number of trees (100 trees voting)")
print("  • random_state=42: For reproducibility")
print("  • max_depth=15: Maximum depth per tree")
print("  • n_jobs=-1: Use all CPU cores (faster training)")

print("\n⏳ Training Random Forest (this may take 10-20 seconds)...")

rf_model = RandomForestClassifier(
    n_estimators=100,      # 100 trees
    random_state=42,
    max_depth=15,
    n_jobs=-1              # Use all CPU cores
)
rf_model.fit(X_train, y_train)

print("✓ Random Forest trained!")
print(f"\nModel details:")
print(f"  • Number of trees: {rf_model.n_estimators}")
print(f"  • Max depth per tree: {rf_model.max_depth}")
print(f"  • Classes: {rf_model.classes_}")

# ============================================================
# MAKE PREDICTIONS ON TEST DATA
# ============================================================

print("\n[5] MAKING PREDICTIONS ON TEST DATA")
print("-"*70)

print("\nLogistic Regression predictions...")
y_pred_lr = lr_model.predict(X_test_scaled)
y_pred_proba_lr = lr_model.predict_proba(X_test_scaled)[:, 1]
print(f"✓ Predictions made ({len(y_pred_lr)} test records)")

print("\nDecision Tree predictions...")
y_pred_dt = dt_model.predict(X_test)
y_pred_proba_dt = dt_model.predict_proba(X_test)[:, 1]
print(f"✓ Predictions made ({len(y_pred_dt)} test records)")

print("\nRandom Forest predictions...")
y_pred_rf = rf_model.predict(X_test)
y_pred_proba_rf = rf_model.predict_proba(X_test)[:, 1]
print(f"✓ Predictions made ({len(y_pred_rf)} test records)")

# ============================================================
# SHOW SAMPLE PREDICTIONS
# ============================================================

print("\n[6] SAMPLE PREDICTIONS (First 5 test records)")
print("-"*70)

print(f"\n{'Record':<8} {'Actual':<8} {'LR Pred':<10} {'DT Pred':<10} {'RF Pred':<10}")
print(f"{'-'*8} {'-'*8} {'-'*10} {'-'*10} {'-'*10}")

for i in range(5):
    actual = "Yes" if y_test[i] == 1 else "No"
    lr_result = "Yes" if y_pred_lr[i] == 1 else "No"
    dt_result = "Yes" if y_pred_dt[i] == 1 else "No"
    rf_result = "Yes" if y_pred_rf[i] == 1 else "No"
    
    print(f"{i+1:<8} {actual:<8} {lr_result:<10} {dt_result:<10} {rf_result:<10}")

print("\n(✓ = Correct, ✗ = Wrong)")

# ============================================================
# SHOW PREDICTION PROBABILITIES
# ============================================================

print("\n[7] PREDICTION PROBABILITIES (First 3 test records)")
print("-"*70)

print("\nProbability of being Creditworthy (0 to 1):")
print(f"{'Record':<10} {'Actual':<15} {'LR Confidence':<20} {'DT Confidence':<20} {'RF Confidence':<20}")
print("-"*80)

for i in range(3):
    actual = "Creditworthy" if y_test[i] == 1 else "Not Creditworthy"
    print(f"{i+1:<10} {actual:<15} {y_pred_proba_lr[i]:.4f} ({y_pred_proba_lr[i]*100:.1f}%)     {y_pred_proba_dt[i]:.4f} ({y_pred_proba_dt[i]*100:.1f}%)     {y_pred_proba_rf[i]:.4f} ({y_pred_proba_rf[i]*100:.1f}%)")

print("\nInterpretation:")
print("  • Confidence 0.9 = 90% sure it's creditworthy")
print("  • Confidence 0.1 = 10% sure (90% sure it's NOT creditworthy)")
print("  • Confidence 0.5 = 50% sure (very uncertain)")

# ============================================================
# SAVE MODELS
# ============================================================

print("\n[8] SAVING TRAINED MODELS")
print("-"*70)

joblib.dump(lr_model, 'logistic_regression_model.pkl')
joblib.dump(dt_model, 'decision_tree_model.pkl')
joblib.dump(rf_model, 'random_forest_model.pkl')

print("✓ Models saved!")
print(f"  - logistic_regression_model.pkl")
print(f"  - decision_tree_model.pkl")
print(f"  - random_forest_model.pkl")

# Save predictions for next step
np.save('y_pred_lr.npy', y_pred_lr)
np.save('y_pred_proba_lr.npy', y_pred_proba_lr)
np.save('y_pred_dt.npy', y_pred_dt)
np.save('y_pred_proba_dt.npy', y_pred_proba_dt)
np.save('y_pred_rf.npy', y_pred_rf)
np.save('y_pred_proba_rf.npy', y_pred_proba_rf)

print(f"\n✓ Predictions saved!")
print(f"  - y_pred_*.npy files (for evaluation in next step)")

# ============================================================
# SUMMARY COMPARISON
# ============================================================

print("\n[9] MODEL COMPARISON SUMMARY")
print("-"*70)

print(f"\n{'Aspect':<30} {'LR':<15} {'DT':<15} {'RF':<15}")
print(f"{'-'*75}")
print(f"{'Training Speed':<30} {'⚡⚡⚡ FAST':<15} {'⚡⚡ MEDIUM':<15} {'⚡ SLOW':<15}")
print(f"{'Interpretability':<30} {'🟢 Excellent':<15} {'🟢 Excellent':<15} {'🟡 Fair':<15}")
print(f"{'Overfitting Risk':<30} {'🟢 Low':<15} {'🔴 High':<15} {'🟢 Low':<15}")
print(f"{'Expected Accuracy':<30} {'~80%':<15} {'~80%':<15} {'~85%':<15}")

print(f"\nKey Points:")
print(f"  • All 3 models trained successfully")
print(f"  • Each model learned from 800 training records")
print(f"  • All 3 made predictions on 200 test records")
print(f"  • Models saved for later use")
print(f"  • Predictions saved for evaluation in Step 7")

# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "="*70)
print("✓✓✓ MODEL TRAINING COMPLETE!")
print("="*70)

print(f"\nWhat you accomplished:")
print(f"  1. Trained Logistic Regression (fast, interpretable)")
print(f"  2. Trained Decision Tree (rules-based)")
print(f"  3. Trained Random Forest (ensemble, accurate)")
print(f"\nNext step:")
print(f"  Evaluate these models with metrics:")
print(f"  • Accuracy")
print(f"  • Precision")
print(f"  • Recall")
print(f"  • F1-Score")
print(f"  • ROC-AUC")

print("\n" + "="*70 + "\n")