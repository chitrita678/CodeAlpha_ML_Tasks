import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler

print("\n" + "="*70)
print("STEP 9: MAKING PREDICTIONS ON NEW APPLICANTS")
print("="*70)

# ============================================================
# LOAD TRAINED MODEL
# ============================================================

print("\n[1] LOADING TRAINED MODEL")
print("-"*70)

rf_model = joblib.load('random_forest_model.pkl')
print("✓ Random Forest model loaded")

# ============================================================
# LOAD FEATURE NAMES
# ============================================================

print("\n[2] LOADING FEATURE NAMES")
print("-"*70)

with open('feature_names.txt', 'r') as f:
    feature_names_str = f.read()
    feature_names = feature_names_str.split(',')

print(f"✓ Loaded {len(feature_names)} feature names")

# ============================================================
# CREATE TEST APPLICANTS (IN RUPEES)
# ============================================================

print("\n[3] CREATING TEST APPLICANTS")
print("-"*70)

# Applicant 1: Good profile (should be approved)
applicant_1 = {
    'Age': 35,
    'Income': 7000000,  # ₹70 Lakhs
    'Loan_Amount': 1500000,  # ₹15 Lakhs
    'Loan_Duration_Months': 60,
    'Previous_Defaults': 0,
    'Employment_Years': 12,
    'Credit_Utilization': 25,
    'Monthly_Debt_Payments': 40000,  # ₹40,000
    'Savings_Account': 2000000,  # ₹20 Lakhs
    'Payment_History_Score': 780,
    'Debt_to_Income_Ratio': (40000*12) / 7000000,
    'Loan_to_Income_Ratio': 1500000 / 7000000,
    'Savings_to_Loan_Ratio': 2000000 / 1500000,
    'Risk_Score': 1000 - 780,
    'Monthly_Income': 7000000 / 12,
    'Monthly_Loan_Payment': 1500000 / 60
}

# Applicant 2: Medium profile (uncertain, needs review)
applicant_2 = {
    'Age': 45,
    'Income': 4500000,  # ₹45 Lakhs
    'Loan_Amount': 2500000,  # ₹25 Lakhs
    'Loan_Duration_Months': 84,
    'Previous_Defaults': 1,
    'Employment_Years': 8,
    'Credit_Utilization': 60,
    'Monthly_Debt_Payments': 100000,  # ₹1,00,000
    'Savings_Account': 600000,  # ₹6 Lakhs
    'Payment_History_Score': 650,
    'Debt_to_Income_Ratio': (100000*12) / 4500000,
    'Loan_to_Income_Ratio': 2500000 / 4500000,
    'Savings_to_Loan_Ratio': 600000 / 2500000,
    'Risk_Score': 1000 - 650,
    'Monthly_Income': 4500000 / 12,
    'Monthly_Loan_Payment': 2500000 / 84
}

# Applicant 3: Poor profile (should be rejected)
applicant_3 = {
    'Age': 28,
    'Income': 2500000,  # ₹25 Lakhs
    'Loan_Amount': 3500000,  # ₹35 Lakhs
    'Loan_Duration_Months': 120,
    'Previous_Defaults': 3,
    'Employment_Years': 2,
    'Credit_Utilization': 95,
    'Monthly_Debt_Payments': 200000,  # ₹2,00,000
    'Savings_Account': 75000,  # ₹75,000
    'Payment_History_Score': 520,
    'Debt_to_Income_Ratio': (200000*12) / 2500000,
    'Loan_to_Income_Ratio': 3500000 / 2500000,
    'Savings_to_Loan_Ratio': 75000 / 3500000,
    'Risk_Score': 1000 - 520,
    'Monthly_Income': 2500000 / 12,
    'Monthly_Loan_Payment': 3500000 / 120
}

print("✓ Created 3 test applicants:")
print("  1. Good profile - should be approved")
print("  2. Medium profile - should be reviewed")
print("  3. Poor profile - should be rejected")

# ============================================================
# MAKE PREDICTIONS
# ============================================================

print("\n[4] MAKING PREDICTIONS")
print("-"*70)

applicants = [applicant_1, applicant_2, applicant_3]
applicant_names = ['Good Profile', 'Medium Profile', 'Poor Profile']

predictions = []

for name, applicant in zip(applicant_names, applicants):
    # Convert to DataFrame
    df_applicant = pd.DataFrame([applicant])
    
    # Convert to numpy array (FIX FOR WARNING)
    X_applicant = df_applicant.values
    
    # Make prediction
    prediction = rf_model.predict(X_applicant)[0]
    probability = rf_model.predict_proba(X_applicant)[0][1]
    
    predictions.append({
        'name': name,
        'prediction': prediction,
        'probability': probability
    })

print("✓ Predictions made!")

# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n[5] PREDICTION RESULTS")
print("-"*70)

for i, (pred, applicant_name) in enumerate(zip(predictions, applicant_names)):
    print(f"\n{'='*70}")
    print(f"APPLICANT #{i+1}: {applicant_name.upper()}")
    print(f"{'='*70}")
    
    # Get applicant details
    applicant = applicants[i]
    
    print(f"\n📋 APPLICANT DETAILS:")
    print(f"  Age: {applicant['Age']} years")
    print(f"  Annual Income: ₹{applicant['Income']:,.0f}")
    print(f"  Loan Amount: ₹{applicant['Loan_Amount']:,.0f}")
    print(f"  Loan Duration: {applicant['Loan_Duration_Months']} months")
    print(f"  Previous Defaults: {applicant['Previous_Defaults']}")
    print(f"  Employment Years: {applicant['Employment_Years']}")
    print(f"  Monthly Debt Payments: ₹{applicant['Monthly_Debt_Payments']:,.0f}")
    print(f"  Savings Account: ₹{applicant['Savings_Account']:,.0f}")
    print(f"  Payment History Score: {applicant['Payment_History_Score']}/850")
    print(f"  Credit Utilization: {applicant['Credit_Utilization']}%")
    
    print(f"\n💰 CALCULATED RATIOS:")
    print(f"  Debt-to-Income Ratio: {applicant['Debt_to_Income_Ratio']:.3f}")
    print(f"    (Annual debt ÷ Annual income)")
    print(f"    Interpretation: Owes {applicant['Debt_to_Income_Ratio']*100:.1f}% of income")
    
    print(f"  Loan-to-Income Ratio: {applicant['Loan_to_Income_Ratio']:.3f}")
    print(f"    (Loan amount ÷ Annual income)")
    print(f"    Interpretation: Loan is {applicant['Loan_to_Income_Ratio']*100:.1f}% of income")
    
    print(f"  Savings-to-Loan Ratio: {applicant['Savings_to_Loan_Ratio']:.3f}")
    print(f"    (Savings ÷ Loan amount)")
    print(f"    Interpretation: Has {applicant['Savings_to_Loan_Ratio']*100:.1f}% of loan in savings")
    
    # Decision
    print(f"\n🤖 MODEL PREDICTION:")
    confidence = pred['probability'] * 100
    decision = "CREDITWORTHY" if pred['prediction'] == 1 else "NOT CREDITWORTHY"
    confidence_text = f"{confidence:.1f}%"
    
    print(f"  Decision: {decision}")
    print(f"  Confidence: {confidence_text}")
    
    # Business recommendation
    print(f"\n💼 BUSINESS RECOMMENDATION:")
    
    if confidence > 70:
        recommendation = "✅ APPROVE"
        reason = "High confidence - Low risk applicant"
        color = "🟢"
    elif confidence > 40:
        recommendation = "⚠️  REVIEW"
        reason = "Medium confidence - Needs manual review"
        color = "🟡"
    else:
        recommendation = "❌ REJECT"
        reason = "Low confidence - High risk applicant"
        color = "🔴"
    
    print(f"  {color} {recommendation}")
    print(f"  Reason: {reason}")
    
    # Explanation
    print(f"\n📝 EXPLANATION:")
    
    if i == 0:  # Good profile
        print(f"  ✓ Good credit score ({applicant['Payment_History_Score']})")
        print(f"  ✓ High income (₹{applicant['Income']:,.0f})")
        print(f"  ✓ Low debt-to-income ratio ({applicant['Debt_to_Income_Ratio']:.2f})")
        print(f"  ✓ Good savings cushion (₹{applicant['Savings_Account']:,.0f})")
        print(f"  ✓ No previous defaults")
        print(f"  → Strong profile, safe approval")
        
    elif i == 1:  # Medium profile
        print(f"  ⚠️  Fair credit score ({applicant['Payment_History_Score']})")
        print(f"  ⚠️  Medium income (₹{applicant['Income']:,.0f})")
        print(f"  ⚠️  High debt-to-income ratio ({applicant['Debt_to_Income_Ratio']:.2f})")
        print(f"  ⚠️  Previous default on record")
        print(f"  ⚠️  High credit utilization ({applicant['Credit_Utilization']}%)")
        print(f"  → Mixed signals, needs manual review")
        
    else:  # Poor profile
        print(f"  ✗ Poor credit score ({applicant['Payment_History_Score']})")
        print(f"  ✗ Low income (₹{applicant['Income']:,.0f})")
        print(f"  ✗ Very high debt-to-income ratio ({applicant['Debt_to_Income_Ratio']:.2f})")
        print(f"  ✗ Multiple defaults ({applicant['Previous_Defaults']})")
        print(f"  ✗ Very high credit utilization ({applicant['Credit_Utilization']}%)")
        print(f"  ✗ Large loan relative to income")
        print(f"  → High risk, safe rejection")

# ============================================================
# DECISION THRESHOLD ANALYSIS
# ============================================================

print(f"\n\n[6] DECISION THRESHOLD ANALYSIS")
print("-"*70)

print("\nThreshold Options and Their Impact:")
print(f"\n{'Confidence Threshold':<25} {'Approve Rate':<20} {'Risk Level':<20}")
print("-"*65)

thresholds = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
for threshold in thresholds:
    approvals = sum(1 for p in predictions if p['probability'] >= threshold)
    approve_rate = (approvals / len(predictions)) * 100 if approvals > 0 else 0
    risk = "Very High" if threshold < 0.4 else "High" if threshold < 0.5 else "Medium" if threshold < 0.6 else "Low" if threshold < 0.7 else "Very Low"
    print(f"{threshold:.0%}{'':<19} {approve_rate:.1f}% of applicants{'':<5} {risk}")

print("\nRecommendation:")
print("  • Use 70% threshold for conservative lending (safe, fewer approvals)")
print("  • Use 50% threshold for balanced approach (moderate risk, more approvals)")
print("  • Use 40% threshold for aggressive lending (higher risk, most approvals)")

# ============================================================
# CREATE CUSTOM APPLICANT OPTION
# ============================================================

print(f"\n[7] CREATE YOUR OWN APPLICANT")
print("-"*70)

print("\nTo create your own applicant, add this to the code:")
print("""
applicant_4 = {
    'Age': 40,
    'Income': 5500000,  # ₹55 Lakhs
    'Loan_Amount': 2000000,  # ₹20 Lakhs
    'Loan_Duration_Months': 60,
    'Previous_Defaults': 0,
    'Employment_Years': 10,
    'Credit_Utilization': 40,
    'Monthly_Debt_Payments': 65000,  # ₹65,000
    'Savings_Account': 1200000,  # ₹12 Lakhs
    'Payment_History_Score': 720,
    'Debt_to_Income_Ratio': (65000*12) / 5500000,
    'Loan_to_Income_Ratio': 2000000 / 5500000,
    'Savings_to_Loan_Ratio': 1200000 / 2000000,
    'Risk_Score': 1000 - 720,
    'Monthly_Income': 5500000 / 12,
    'Monthly_Loan_Payment': 2000000 / 60
}

# Then add to lists:
applicants.append(applicant_4)
applicant_names.append('Your Custom Name')
""")

# ============================================================
# SAVE PREDICTIONS TO CSV
# ============================================================

print(f"\n[8] SAVING PREDICTIONS")
print("-"*70)

# Create results dataframe
results = []
for i, (pred, applicant) in enumerate(zip(predictions, applicants)):
    results.append({
        'Applicant': applicant_names[i],
        'Income': f"₹{applicant['Income']:,.0f}",
        'Loan_Amount': f"₹{applicant['Loan_Amount']:,.0f}",
        'Payment_History_Score': applicant['Payment_History_Score'],
        'Previous_Defaults': applicant['Previous_Defaults'],
        'Model_Prediction': 'Creditworthy' if pred['prediction'] == 1 else 'Not Creditworthy',
        'Confidence': f"{pred['probability']*100:.2f}%",
        'Decision': 'APPROVE' if pred['probability'] > 0.7 else 'REVIEW' if pred['probability'] > 0.4 else 'REJECT'
    })

results_df = pd.DataFrame(results)
results_df.to_csv('prediction_results.csv', index=False)
print("✓ Saved prediction results to 'prediction_results.csv'")

# ============================================================
# PRODUCTION WORKFLOW
# ============================================================

print(f"\n[9] PRODUCTION WORKFLOW")
print("-"*70)

print("\nHow to use this model in production:")
print("""
1. Customer applies for loan
2. Collect their financial data:
   - Age, Income, Employment years, etc.
   - Loan details (amount, duration)
   - Credit history (payment score, defaults)
3. Calculate engineered features:
   - Debt-to-Income ratio
   - Loan-to-Income ratio
   - Savings-to-Loan ratio
4. Run model prediction
5. Make business decision:
   - >70% confidence: Auto-approve
   - 40-70% confidence: Send to human reviewer
   - <40% confidence: Auto-reject
6. Explain decision to customer using top features:
   - Payment history
   - Income
   - Debt-to-income ratio
""")

# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "="*70)
print("✓✓✓ PREDICTIONS COMPLETE!")
print("="*70)

print(f"\nSummary of Results:")
print(f"  • Applicant 1 (Good): {predictions[0]['probability']*100:.1f}% confidence → APPROVE")
print(f"  • Applicant 2 (Medium): {predictions[1]['probability']*100:.1f}% confidence → REVIEW")
print(f"  • Applicant 3 (Poor): {predictions[2]['probability']*100:.1f}% confidence → REJECT")

print(f"\nFiles Generated:")
print(f"  • prediction_results.csv - Prediction results table")
