import numpy as np
import pandas as pd

np.random.seed(42)
n = 1000

# Age: 18 to 70
age = np.random.randint(18, 71, n)

# Income: realistic Indian annual income, ₹1.5L to ₹80L, centered around ₹10L
income = np.random.normal(1000000, 700000, n)
income = np.clip(income, 150000, 8000000)

# Loan Amount: typically 0.1x to 3x annual income
loan_multiplier = np.random.uniform(0.1, 3.0, n)
loan_amount = income * loan_multiplier
loan_amount = np.clip(loan_amount, 50000, 5000000)

# Loan Duration: 12 to 360 months
loan_duration = np.random.randint(12, 361, n)

# Previous Defaults: weighted toward lower values
previous_defaults = np.random.choice([0, 1, 2, 3, 4], size=n, p=[0.45, 0.25, 0.15, 0.10, 0.05])

# Employment Years: 0 to 40
employment_years = np.random.randint(0, 41, n)

# Credit Utilization: 0 to 100%
credit_utilization = np.random.uniform(0, 100, n)

# Monthly Debt Payments: realistic fraction of monthly income
monthly_income_temp = income / 12
debt_fraction = np.random.uniform(0.05, 0.6, n)
monthly_debt_payments = monthly_income_temp * debt_fraction
monthly_debt_payments = np.clip(monthly_debt_payments, 2000, 200000)

# Savings Account: fraction/multiple of income
savings_fraction = np.random.uniform(0.01, 0.5, n)
savings_account = income * savings_fraction
savings_account = np.clip(savings_account, 5000, 3000000)

# Payment History Score: 300 to 850 (FICO-style)
payment_history_score = np.random.normal(650, 120, n)
payment_history_score = np.clip(payment_history_score, 300, 850)

# Build dataframe
df = pd.DataFrame({
    'Age': age,
    'Income': income.round(2),
    'Loan_Amount': loan_amount.round(2),
    'Loan_Duration_Months': loan_duration,
    'Previous_Defaults': previous_defaults,
    'Employment_Years': employment_years,
    'Credit_Utilization': credit_utilization.round(2),
    'Monthly_Debt_Payments': monthly_debt_payments.round(2),
    'Savings_Account': savings_account.round(2),
    'Payment_History_Score': payment_history_score.round(0)
})

# Determine creditworthiness based on realistic rupee thresholds
score = (
    (df['Income'] > 600000).astype(int) +
    (df['Previous_Defaults'] < 2).astype(int) +
    (df['Payment_History_Score'] > 600).astype(int)
)

# Need at least 2 of 3 conditions met to be creditworthy
creditworthy = (score >= 2).astype(int)

# Add 15% label noise for realism
noise_mask = np.random.random(n) < 0.15
creditworthy = np.where(noise_mask, 1 - creditworthy, creditworthy)

df['Creditworthy'] = creditworthy

df.to_csv('credit_data.csv', index=False)

print("✓ Dataset created: credit_data.csv")
print(f"✓ Total records: {len(df)}")
print(f"✓ Creditworthy: {df['Creditworthy'].sum()} ({df['Creditworthy'].mean()*100:.1f}%)")
print(f"✓ Not Creditworthy: {(1-df['Creditworthy']).sum()} ({(1-df['Creditworthy'].mean())*100:.1f}%)")
print("\nFeature ranges:")
print(df.describe())