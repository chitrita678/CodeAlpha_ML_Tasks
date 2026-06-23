import requests
import json

# API URL
API_URL = "http://localhost:5000"

print("\n" + "="*70)
print("TESTING CREDIT SCORING API")
print("="*70)

# ============================================================
# TEST 1: HEALTH CHECK
# ============================================================

print("\n[TEST 1] Health Check")
print("-"*70)

response = requests.get(f"{API_URL}/health")
print(f"Status: {response.status_code}")
print(f"Response: {response.json()}")

# ============================================================
# TEST 2: GET FEATURES
# ============================================================

print("\n[TEST 2] Get Features")
print("-"*70)

response = requests.get(f"{API_URL}/features")
data = response.json()
print(f"Status: {response.status_code}")
print(f"Features: {data['features']}")
print(f"Count: {data['count']}")

# ============================================================
# TEST 3: SINGLE PREDICTION (GOOD APPLICANT)
# ============================================================

print("\n[TEST 3] Predict Good Applicant")
print("-"*70)

good_applicant = {
    'Age': 35,
    'Income': 7000000,
    'Loan_Amount': 1500000,
    'Loan_Duration_Months': 60,
    'Previous_Defaults': 0,
    'Employment_Years': 12,
    'Credit_Utilization': 25,
    'Monthly_Debt_Payments': 40000,
    'Savings_Account': 2000000,
    'Payment_History_Score': 780,
    'Debt_to_Income_Ratio': (40000*12) / 7000000,
    'Loan_to_Income_Ratio': 1500000 / 7000000,
    'Savings_to_Loan_Ratio': 2000000 / 1500000,
    'Risk_Score': 1000 - 780,
    'Monthly_Income': 7000000 / 12,
    'Monthly_Loan_Payment': 1500000 / 60
}

response = requests.post(f"{API_URL}/predict", json=good_applicant)
print(f"Status: {response.status_code}")
print(json.dumps(response.json(), indent=2, ensure_ascii=False))

# ============================================================
# TEST 4: SINGLE PREDICTION (POOR APPLICANT)
# ============================================================

print("\n[TEST 4] Predict Poor Applicant")
print("-"*70)

poor_applicant = {
    'Age': 28,
    'Income': 2500000,
    'Loan_Amount': 3500000,
    'Loan_Duration_Months': 120,
    'Previous_Defaults': 3,
    'Employment_Years': 2,
    'Credit_Utilization': 95,
    'Monthly_Debt_Payments': 200000,
    'Savings_Account': 75000,
    'Payment_History_Score': 520,
    'Debt_to_Income_Ratio': (200000*12) / 2500000,
    'Loan_to_Income_Ratio': 3500000 / 2500000,
    'Savings_to_Loan_Ratio': 75000 / 3500000,
    'Risk_Score': 1000 - 520,
    'Monthly_Income': 2500000 / 12,
    'Monthly_Loan_Payment': 3500000 / 120
}

response = requests.post(f"{API_URL}/predict", json=poor_applicant)
print(f"Status: {response.status_code}")
print(json.dumps(response.json(), indent=2, ensure_ascii=False))

# ============================================================
# TEST 5: BATCH PREDICTION
# ============================================================

print("\n[TEST 5] Batch Prediction (Multiple Applicants)")
print("-"*70)

batch_data = {
    'applicants': [good_applicant, poor_applicant]
}

response = requests.post(f"{API_URL}/predict-batch", json=batch_data)
print(f"Status: {response.status_code}")
print(json.dumps(response.json(), indent=2, ensure_ascii=False))

print("\n" + "="*70)
print("✓ ALL TESTS COMPLETE!")
print("="*70 + "\n")