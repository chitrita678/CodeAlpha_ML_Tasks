import pandas as pd
import numpy as np

print("\n" + "="*70)
print("STEP 4: FEATURE ENGINEERING")
print("="*70)

# Load your data
df = pd.read_csv('credit_data.csv')

print(f"\n[1] ORIGINAL DATA")
print("-"*70)
print(f"Original features: {df.shape[1]}")
print(f"Original feature names:")
for i, col in enumerate(df.columns, 1):
    print(f"  {i}. {col}")

# ============================================================
# CREATE NEW FEATURES
# ============================================================

print(f"\n[2] CREATING NEW FEATURES...")
print("-"*70)

# Feature 1: Debt-to-Income Ratio
# How much of their income goes to debt payments?
# Formula: (Monthly Debt × 12) ÷ Annual Income
# Lower is better (means more money left over)
df['Debt_to_Income_Ratio'] = (df['Monthly_Debt_Payments'] * 12) / (df['Income'] + 1)
print("✓ Created: Debt_to_Income_Ratio")
print(f"  Example: If debt=$1000/month, income=$60k/year")
print(f"  Ratio = (1000*12) / 60000 = 0.20 (they owe 20% of income)")

# Feature 2: Loan-to-Income Ratio
# Is the loan amount reasonable compared to their income?
# Formula: Loan Amount ÷ Annual Income
# Lower is better (means loan is not too big)
df['Loan_to_Income_Ratio'] = df['Loan_Amount'] / (df['Income'] + 1)
print("\n✓ Created: Loan_to_Income_Ratio")
print(f"  Example: If loan=$20k, income=$80k/year")
print(f"  Ratio = 20000 / 80000 = 0.25 (loan is 25% of income)")

# Feature 3: Savings-to-Loan Ratio
# Do they have emergency savings? (safety cushion)
# Formula: Savings ÷ Loan Amount
# Higher is better (more savings = safer)
df['Savings_to_Loan_Ratio'] = df['Savings_Account'] / (df['Loan_Amount'] + 1)
print("\n✓ Created: Savings_to_Loan_Ratio")
print(f"  Example: If savings=$15k, loan=$20k")
print(f"  Ratio = 15000 / 20000 = 0.75 (they have 75% of loan in savings)")

# Feature 4: Risk Score
# Inverse of payment history (higher = more risky)
# Formula: 1000 - Payment History Score
# Lower is better (lower risk)
df['Risk_Score'] = 1000 - df['Payment_History_Score']
print("\n✓ Created: Risk_Score")
print(f"  Example: If payment history = 750")
print(f"  Risk Score = 1000 - 750 = 250 (low risk)")

# Feature 5: Monthly Income
# For easier calculations and understanding
# Formula: Annual Income ÷ 12
df['Monthly_Income'] = df['Income'] / 12
print("\n✓ Created: Monthly_Income")
print(f"  Example: If annual income = $60,000")
print(f"  Monthly Income = 60000 / 12 = $5,000")

# Feature 6: Monthly Loan Payment
# What's the monthly loan payment?
# Formula: Loan Amount ÷ Loan Duration (months)
df['Monthly_Loan_Payment'] = df['Loan_Amount'] / (df['Loan_Duration_Months'] + 1)
print("\n✓ Created: Monthly_Loan_Payment")
print(f"  Example: If loan=$20k, duration=60 months")
print(f"  Monthly payment = 20000 / 60 = $333/month")

# ============================================================
# SHOW NEW FEATURES
# ============================================================

print(f"\n[3] NEW FEATURES CREATED")
print("-"*70)
new_features = ['Debt_to_Income_Ratio', 'Loan_to_Income_Ratio', 
                'Savings_to_Loan_Ratio', 'Risk_Score', 
                'Monthly_Income', 'Monthly_Loan_Payment']

print(f"Total features now: {df.shape[1]}")
print(f"\nNew features (6 added):")
for i, feature in enumerate(new_features, 1):
    print(f"  {i}. {feature}")

# ============================================================
# SHOW SOME EXAMPLES
# ============================================================

print(f"\n[4] EXAMPLE: HOW FEATURES WERE CREATED")
print("-"*70)

# Pick first 3 rows to show the calculation
for idx in range(3):
    print(f"\nApplicant #{idx + 1}:")
    print(f"  Original data:")
    print(f"    - Income: ${df.loc[idx, 'Income']:,.0f}/year (${df.loc[idx, 'Monthly_Income']:,.0f}/month)")
    print(f"    - Monthly Debt: ${df.loc[idx, 'Monthly_Debt_Payments']:,.0f}")
    print(f"    - Loan Amount: ${df.loc[idx, 'Loan_Amount']:,.0f}")
    print(f"    - Loan Duration: {df.loc[idx, 'Loan_Duration_Months']} months")
    print(f"    - Savings: ${df.loc[idx, 'Savings_Account']:,.0f}")
    print(f"    - Payment History Score: {df.loc[idx, 'Payment_History_Score']}")
    
    print(f"  Engineered features:")
    print(f"    - Debt-to-Income: {df.loc[idx, 'Debt_to_Income_Ratio']:.4f} (lower=better)")
    print(f"    - Loan-to-Income: {df.loc[idx, 'Loan_to_Income_Ratio']:.4f} (lower=better)")
    print(f"    - Savings-to-Loan: {df.loc[idx, 'Savings_to_Loan_Ratio']:.4f} (higher=better)")
    print(f"    - Risk Score: {df.loc[idx, 'Risk_Score']:.0f} (lower=better)")
    print(f"    - Monthly Payment: ${df.loc[idx, 'Monthly_Loan_Payment']:.0f}")

# ============================================================
# SAVE THE DATA
# ============================================================

print(f"\n[5] SAVING ENGINEERED DATA")
print("-"*70)

df.to_csv('credit_data_engineered.csv', index=False)
print("✓ Saved as 'credit_data_engineered.csv'")

# ============================================================
# SHOW SUMMARY
# ============================================================

print(f"\n[6] FEATURE STATISTICS")
print("-"*70)
print(f"\nNew features overview:")
print(df[new_features].describe())

# ============================================================
# SUMMARY
# ============================================================

print("\n" + "="*70)
print("✓✓✓ FEATURE ENGINEERING COMPLETE!")
print("="*70)
print(f"\nSummary:")
print(f"  • Started with: 11 features")
print(f"  • Added: 6 new engineered features")
print(f"  • Now have: {df.shape[1]} features")
print(f"\nWhy these features?")
print(f"  • Ratios show relationships better than raw numbers")
print(f"  • Debt-to-Income shows if they can afford the loan")
print(f"  • Savings-to-Loan shows if they have emergency funds")
print(f"  • Risk Score makes payment history easier to interpret")
