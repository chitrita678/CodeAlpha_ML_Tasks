import joblib
import pandas as pd
import numpy as np

rf_model = joblib.load('random_forest_model.pkl')
lr_model = joblib.load('logistic_regression_model.pkl')
dt_model = joblib.load('decision_tree_model.pkl')
scaler = joblib.load('scaler.pkl')

with open('feature_names.txt', 'r') as f:
    feature_names = [f.strip() for f in f.read().strip().split(',')]

print("Feature order being used:")
print(feature_names)
print()

def build_applicant(income, loan, duration, defaults, employment, utilization, debt, savings, score, age=35):
    debt_to_income = (debt * 12) / income
    loan_to_income = loan / income
    savings_to_loan = savings / loan if loan > 0 else 0
    risk_score = 1000 - score
    monthly_income = income / 12
    monthly_payment = loan / duration

    data = {
        'Age': age, 'Income': income, 'Loan_Amount': loan, 'Loan_Duration_Months': duration,
        'Previous_Defaults': defaults, 'Employment_Years': employment, 'Credit_Utilization': utilization,
        'Monthly_Debt_Payments': debt, 'Savings_Account': savings, 'Payment_History_Score': score,
        'Debt_to_Income_Ratio': debt_to_income, 'Loan_to_Income_Ratio': loan_to_income,
        'Savings_to_Loan_Ratio': savings_to_loan, 'Risk_Score': risk_score,
        'Monthly_Income': monthly_income, 'Monthly_Loan_Payment': monthly_payment
    }
    df = pd.DataFrame([{f: data[f] for f in feature_names}])
    return df

def test_case(name, income, loan, duration, defaults, employment, utilization, debt, savings, score):
    df = build_applicant(income, loan, duration, defaults, employment, utilization, debt, savings, score)
    X = df.values
    X_scaled = scaler.transform(X)

    rf_prob = rf_model.predict_proba(X)[0][1]
    dt_prob = dt_model.predict_proba(X)[0][1]
    lr_prob = lr_model.predict_proba(X_scaled)[0][1]

    print(f"--- {name} ---")
    print(f"Random Forest:       {rf_prob*100:.2f}%")
    print(f"Decision Tree:       {dt_prob*100:.2f}%")
    print(f"Logistic Regression: {lr_prob*100:.2f}%")
    print()

test_case("WORST CASE", income=100000, loan=5000000, duration=60, defaults=5,
          employment=0, utilization=95, debt=80000, savings=1000, score=300)

test_case("BEST CASE", income=7000000, loan=1500000, duration=60, defaults=0,
          employment=12, utilization=10, debt=20000, savings=2000000, score=800)