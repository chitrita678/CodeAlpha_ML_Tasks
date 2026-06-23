import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report, roc_curve, auc)

print("\n" + "="*70)
print("STEP 7: EVALUATING MODELS")
print("="*70)

# ============================================================
# LOAD TEST DATA AND PREDICTIONS
# ============================================================

print("\n[1] LOADING TEST DATA AND PREDICTIONS")
print("-"*70)

# Load test data
y_test = np.load('y_test.npy')
print(f"✓ Test data loaded: {len(y_test)} records")

# Load Logistic Regression predictions
y_pred_lr = np.load('y_pred_lr.npy')
y_pred_proba_lr = np.load('y_pred_proba_lr.npy')
print(f"✓ Logistic Regression predictions loaded")

# Load Decision Tree predictions
y_pred_dt = np.load('y_pred_dt.npy')
y_pred_proba_dt = np.load('y_pred_proba_dt.npy')
print(f"✓ Decision Tree predictions loaded")

# Load Random Forest predictions
y_pred_rf = np.load('y_pred_rf.npy')
y_pred_proba_rf = np.load('y_pred_proba_rf.npy')
print(f"✓ Random Forest predictions loaded")

# ============================================================
# CALCULATE METRICS FUNCTION
# ============================================================

def evaluate_model(y_true, y_pred, y_pred_proba, model_name):
    """Calculate all evaluation metrics for a model"""
    
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    roc_auc = roc_auc_score(y_true, y_pred_proba)
    
    return {
        'Model': model_name,
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1,
        'ROC-AUC': roc_auc
    }

# ============================================================
# EVALUATE ALL MODELS
# ============================================================

print("\n[2] CALCULATING METRICS FOR ALL MODELS")
print("-"*70)

print("\nEvaluating Logistic Regression...")
results_lr = evaluate_model(y_test, y_pred_lr, y_pred_proba_lr, 'Logistic Regression')

print("\nEvaluating Decision Tree...")
results_dt = evaluate_model(y_test, y_pred_dt, y_pred_proba_dt, 'Decision Tree')

print("\nEvaluating Random Forest...")
results_rf = evaluate_model(y_test, y_pred_rf, y_pred_proba_rf, 'Random Forest')

print("\n✓ All metrics calculated!")

# ============================================================
# DISPLAY METRICS IN DETAIL
# ============================================================

print("\n[3] DETAILED METRICS FOR EACH MODEL")
print("-"*70)

print("\n" + "╔" + "="*68 + "╗")
print("║" + " "*15 + "LOGISTIC REGRESSION" + " "*35 + "║")
print("╚" + "="*68 + "╝")
print(f"\nAccuracy:  {results_lr['Accuracy']:.4f}  ({results_lr['Accuracy']*100:.2f}%)")
print(f"  → Out of 200 test records, {int(results_lr['Accuracy']*200)} were predicted correctly")

print(f"\nPrecision: {results_lr['Precision']:.4f}  ({results_lr['Precision']*100:.2f}%)")
print(f"  → When we say 'APPROVED', we're right {results_lr['Precision']*100:.1f}% of the time")

print(f"\nRecall:    {results_lr['Recall']:.4f}  ({results_lr['Recall']*100:.2f}%)")
print(f"  → We catch {results_lr['Recall']*100:.1f}% of all creditworthy people")

print(f"\nF1-Score:  {results_lr['F1-Score']:.4f}  ({results_lr['F1-Score']*100:.2f}%)")
print(f"  → Balanced score between precision & recall")

print(f"\nROC-AUC:   {results_lr['ROC-AUC']:.4f}")
print(f"  → Ability to distinguish classes (0.5=random, 1.0=perfect)")

print("\n" + "╔" + "="*68 + "╗")
print("║" + " "*18 + "DECISION TREE" + " "*38 + "║")
print("╚" + "="*68 + "╝")
print(f"\nAccuracy:  {results_dt['Accuracy']:.4f}  ({results_dt['Accuracy']*100:.2f}%)")
print(f"  → Out of 200 test records, {int(results_dt['Accuracy']*200)} were predicted correctly")

print(f"\nPrecision: {results_dt['Precision']:.4f}  ({results_dt['Precision']*100:.2f}%)")
print(f"  → When we say 'APPROVED', we're right {results_dt['Precision']*100:.1f}% of the time")

print(f"\nRecall:    {results_dt['Recall']:.4f}  ({results_dt['Recall']*100:.2f}%)")
print(f"  → We catch {results_dt['Recall']*100:.1f}% of all creditworthy people")

print(f"\nF1-Score:  {results_dt['F1-Score']:.4f}  ({results_dt['F1-Score']*100:.2f}%)")
print(f"  → Balanced score between precision & recall")

print(f"\nROC-AUC:   {results_dt['ROC-AUC']:.4f}")
print(f"  → Ability to distinguish classes (0.5=random, 1.0=perfect)")

print("\n" + "╔" + "="*68 + "╗")
print("║" + " "*18 + "RANDOM FOREST" + " "*37 + "║")
print("╚" + "="*68 + "╝")
print(f"\nAccuracy:  {results_rf['Accuracy']:.4f}  ({results_rf['Accuracy']*100:.2f}%)")
print(f"  → Out of 200 test records, {int(results_rf['Accuracy']*200)} were predicted correctly")

print(f"\nPrecision: {results_rf['Precision']:.4f}  ({results_rf['Precision']*100:.2f}%)")
print(f"  → When we say 'APPROVED', we're right {results_rf['Precision']*100:.1f}% of the time")

print(f"\nRecall:    {results_rf['Recall']:.4f}  ({results_rf['Recall']*100:.2f}%)")
print(f"  → We catch {results_rf['Recall']*100:.1f}% of all creditworthy people")

print(f"\nF1-Score:  {results_rf['F1-Score']:.4f}  ({results_rf['F1-Score']*100:.2f}%)")
print(f"  → Balanced score between precision & recall")

print(f"\nROC-AUC:   {results_rf['ROC-AUC']:.4f}")
print(f"  → Ability to distinguish classes (0.5=random, 1.0=perfect)")

# ============================================================
# CREATE COMPARISON TABLE
# ============================================================

print("\n[4] MODEL COMPARISON TABLE")
print("-"*70)

results_df = pd.DataFrame([results_lr, results_dt, results_rf])
print("\n" + results_df.to_string(index=False))

# Find best model for each metric
print("\n\nBest Models by Metric:")
print("-"*70)
for metric in ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']:
    best_idx = results_df[metric].idxmax()
    best_model = results_df.loc[best_idx, 'Model']
    best_value = results_df.loc[best_idx, metric]
    print(f"  {metric:<15} → {best_model:<25} ({best_value:.4f})")

# ============================================================
# DETAILED CLASSIFICATION REPORTS
# ============================================================

print("\n[5] DETAILED CLASSIFICATION REPORTS")
print("-"*70)

print("\n" + "="*70)
print("LOGISTIC REGRESSION - DETAILED REPORT")
print("="*70)
print(classification_report(y_test, y_pred_lr, target_names=['Not Creditworthy', 'Creditworthy']))

print("="*70)
print("DECISION TREE - DETAILED REPORT")
print("="*70)
print(classification_report(y_test, y_pred_dt, target_names=['Not Creditworthy', 'Creditworthy']))

print("="*70)
print("RANDOM FOREST - DETAILED REPORT")
print("="*70)
print(classification_report(y_test, y_pred_rf, target_names=['Not Creditworthy', 'Creditworthy']))

# ============================================================
# CONFUSION MATRICES
# ============================================================

print("\n[6] CREATING CONFUSION MATRICES")
print("-"*70)

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
fig.suptitle('Confusion Matrices - Model Comparison', fontsize=14, fontweight='bold')

# Logistic Regression
cm_lr = confusion_matrix(y_test, y_pred_lr)
sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=['Not Creditworthy', 'Creditworthy'],
            yticklabels=['Not Creditworthy', 'Creditworthy'],
            cbar=False)
axes[0].set_title('Logistic Regression')
axes[0].set_ylabel('True Label')
axes[0].set_xlabel('Predicted Label')

# Decision Tree
cm_dt = confusion_matrix(y_test, y_pred_dt)
sns.heatmap(cm_dt, annot=True, fmt='d', cmap='Greens', ax=axes[1],
            xticklabels=['Not Creditworthy', 'Creditworthy'],
            yticklabels=['Not Creditworthy', 'Creditworthy'],
            cbar=False)
axes[1].set_title('Decision Tree')
axes[1].set_ylabel('True Label')
axes[1].set_xlabel('Predicted Label')

# Random Forest
cm_rf = confusion_matrix(y_test, y_pred_rf)
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Oranges', ax=axes[2],
            xticklabels=['Not Creditworthy', 'Creditworthy'],
            yticklabels=['Not Creditworthy', 'Creditworthy'],
            cbar=False)
axes[2].set_title('Random Forest')
axes[2].set_ylabel('True Label')
axes[2].set_xlabel('Predicted Label')

plt.tight_layout()
plt.savefig('02_confusion_matrices.png', dpi=300, bbox_inches='tight')
print("✓ Saved confusion matrices as '02_confusion_matrices.png'")
plt.close()

# ============================================================
# EXPLAIN CONFUSION MATRIX
# ============================================================

print("\n[7] UNDERSTANDING CONFUSION MATRICES")
print("-"*70)

print("\nConfusion Matrix Breakdown:")
print(f"\n{'':.<40} TN={cm_rf[0,0]:<3} FP={cm_rf[0,1]:<3} (Predicted Negative)")
print(f"{'Not Creditworthy (Actual)':.<40}")
print(f"{'':.<40} FN={cm_rf[1,0]:<3} TP={cm_rf[1,1]:<3} (Predicted Positive)")
print(f"{'Creditworthy (Actual)':.<40}")

print("\nTerms:")
print(f"  TP (True Positive):   We said YES, and they ARE creditworthy ✓")
print(f"  TN (True Negative):   We said NO, and they ARE NOT creditworthy ✓")
print(f"  FP (False Positive):  We said YES, but they are NOT creditworthy ✗ (Cost bank money)")
print(f"  FN (False Negative):  We said NO, but they ARE creditworthy ✗ (Lose business)")

print(f"\nRandom Forest Matrix:")
print(f"  TP = {cm_rf[1,1]}  (correctly approved)")
print(f"  TN = {cm_rf[0,0]}  (correctly rejected)")
print(f"  FP = {cm_rf[0,1]}  (incorrectly approved - risky!)")
print(f"  FN = {cm_rf[1,0]}  (incorrectly rejected - lose business!)")

# ============================================================
# ROC CURVES
# ============================================================

print("\n[8] CREATING ROC CURVES")
print("-"*70)

plt.figure(figsize=(10, 8))

# Logistic Regression ROC
fpr_lr, tpr_lr, _ = roc_curve(y_test, y_pred_proba_lr)
auc_lr = auc(fpr_lr, tpr_lr)
plt.plot(fpr_lr, tpr_lr, label=f'Logistic Regression (AUC = {auc_lr:.4f})', linewidth=2.5, marker='o', markersize=3)

# Decision Tree ROC
fpr_dt, tpr_dt, _ = roc_curve(y_test, y_pred_proba_dt)
auc_dt = auc(fpr_dt, tpr_dt)
plt.plot(fpr_dt, tpr_dt, label=f'Decision Tree (AUC = {auc_dt:.4f})', linewidth=2.5, marker='s', markersize=3)

# Random Forest ROC
fpr_rf, tpr_rf, _ = roc_curve(y_test, y_pred_proba_rf)
auc_rf = auc(fpr_rf, tpr_rf)
plt.plot(fpr_rf, tpr_rf, label=f'Random Forest (AUC = {auc_rf:.4f})', linewidth=2.5, marker='^', markersize=3)

# Random classifier baseline
plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier (AUC = 0.5)', linewidth=1.5, alpha=0.7)

plt.xlabel('False Positive Rate (1 - Specificity)', fontsize=12)
plt.ylabel('True Positive Rate (Sensitivity)', fontsize=12)
plt.title('ROC Curves - Model Comparison', fontsize=14, fontweight='bold')
plt.legend(fontsize=11, loc='lower right')
plt.grid(True, alpha=0.3)
plt.xlim([-0.01, 1.01])
plt.ylim([-0.01, 1.01])
plt.tight_layout()
plt.savefig('03_roc_curves.png', dpi=300, bbox_inches='tight')
print("✓ Saved ROC curves as '03_roc_curves.png'")
plt.close()

# ============================================================
# EXPLAIN ROC CURVES
# ============================================================

print("\n[9] UNDERSTANDING ROC CURVES")
print("-"*70)

print("\nWhat is ROC Curve?")
print("  • ROC = Receiver Operating Characteristic")
print("  • Shows trade-off between True Positive Rate and False Positive Rate")
print("  • X-axis: False Positive Rate (bad predictions on negative cases)")
print("  • Y-axis: True Positive Rate (good predictions on positive cases)")

print("\nInterpretation:")
print("  • Curve in top-left corner = Good model (high TPR, low FPR)")
print("  • Curve on diagonal = Random guessing (no better than coin flip)")
print("  • Curve in bottom-right = Bad model (low TPR, high FPR)")

print(f"\nModel Performance:")
print(f"  • Logistic Regression AUC: {auc_lr:.4f}")
print(f"  • Decision Tree AUC: {auc_dt:.4f}")
print(f"  • Random Forest AUC: {auc_rf:.4f}")

# ============================================================
# FIND BEST MODEL
# ============================================================

print("\n[10] FINDING THE BEST MODEL")
print("-"*70)

best_by_roc = results_df.loc[results_df['ROC-AUC'].idxmax()]
print(f"\nBest model by ROC-AUC: {best_by_roc['Model']}")
print(f"  Accuracy:  {best_by_roc['Accuracy']:.4f}")
print(f"  Precision: {best_by_roc['Precision']:.4f}")
print(f"  Recall:    {best_by_roc['Recall']:.4f}")
print(f"  F1-Score:  {best_by_roc['F1-Score']:.4f}")
print(f"  ROC-AUC:   {best_by_roc['ROC-AUC']:.4f}")

print("\nWhy ROC-AUC?")
print("  • Most comprehensive metric")
print("  • Works well with imbalanced data")
print("  • Measures overall discriminative ability")
print("  • Standard metric for model comparison")

# ============================================================
# SUMMARY AND RECOMMENDATIONS
# ============================================================

print("\n[11] SUMMARY & RECOMMENDATIONS")
print("-"*70)

print("\n✓ Model Evaluation Complete!")
print("\nKey Findings:")
print(f"  1. Best Overall: {best_by_roc['Model']}")
print(f"  2. Highest Accuracy: {results_df.loc[results_df['Accuracy'].idxmax(), 'Model']}")
print(f"  3. Highest Precision: {results_df.loc[results_df['Precision'].idxmax(), 'Model']}")
print(f"  4. Highest Recall: {results_df.loc[results_df['Recall'].idxmax(), 'Model']}")

print("\nRecommendations:")
if best_by_roc['Model'] == 'Random Forest':
    print("  • Use Random Forest for production")
    print("  • It has best overall performance")
    print("  • Trade-off: Slower but more accurate")
elif best_by_roc['Model'] == 'Logistic Regression':
    print("  • Use Logistic Regression for production")
    print("  • Very fast and interpretable")
    print("  • Easy to explain to stakeholders")
else:
    print("  • Use Decision Tree for production")
    print("  • Good interpretability with rules")

# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "="*70)
print("✓✓✓ MODEL EVALUATION COMPLETE!")
print("="*70)

print(f"\nFiles Generated:")
print(f"  • 02_confusion_matrices.png - Confusion matrix visualization")
print(f"  • 03_roc_curves.png - ROC curve comparison")

print(f"\nMetrics Calculated:")
print(f"  • Accuracy, Precision, Recall, F1-Score, ROC-AUC")
print(f"  • Classification reports for each model")
print(f"  • Confusion matrices for each model")

print("\n" + "="*70 + "\n")