import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

print("\n" + "="*70)
print("STEP 3: EXPLORING YOUR CREDIT DATA")
print("="*70)

# Load the data you created
df = pd.read_csv('credit_data.csv')

# ============================================================
# PART 1: BASIC INFORMATION
# ============================================================
print("\n[1] DATASET OVERVIEW")
print("-"*70)
print(f"Total rows (records): {len(df)}")
print(f"Total columns (features): {df.shape[1]}")
print(f"\nData types:")
print(df.dtypes)

print(f"\nMissing values:")
missing = df.isnull().sum()
if missing.sum() == 0:
    print("✓ No missing values! Data is clean.")
else:
    print(missing)

# ============================================================
# PART 2: FIRST FEW ROWS
# ============================================================
print("\n[2] FIRST 5 RECORDS")
print("-"*70)
print(df.head())

# ============================================================
# PART 3: SUMMARY STATISTICS
# ============================================================
print("\n[3] STATISTICAL SUMMARY")
print("-"*70)
print(df.describe())

# ============================================================
# PART 4: TARGET DISTRIBUTION
# ============================================================
print("\n[4] CREDITWORTHY DISTRIBUTION")
print("-"*70)
creditworthy_counts = df['Creditworthy'].value_counts()
print(f"Creditworthy (Yes): {creditworthy_counts[1]}")
print(f"Not Creditworthy (No): {creditworthy_counts[0]}")
print(f"\nPercentage:")
print(f"  Creditworthy: {(creditworthy_counts[1]/len(df))*100:.1f}%")
print(f"  Not Creditworthy: {(creditworthy_counts[0]/len(df))*100:.1f}%")

# ============================================================
# PART 5: CORRELATIONS
# ============================================================
print("\n[5] FEATURE CORRELATIONS WITH CREDITWORTHINESS")
print("-"*70)
print("(Higher = More related to creditworthiness)")
print()
correlation = df.corr()['Creditworthy'].sort_values(ascending=False)
for feature, corr_value in correlation.items():
    print(f"  {feature:.<40} {corr_value:>7.4f}")

# ============================================================
# PART 6: CREATE VISUALIZATIONS
# ============================================================
print("\n[6] CREATING VISUALIZATIONS...")
print("-"*70)

# Create a figure with 6 subplots
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('Credit Scoring - Data Exploration', fontsize=16, fontweight='bold')

# Subplot 1: Income by Creditworthiness
df.boxplot(column='Income', by='Creditworthy', ax=axes[0, 0])
axes[0, 0].set_title('Income by Creditworthiness')
axes[0, 0].set_xlabel('Creditworthy (0=No, 1=Yes)')
axes[0, 0].set_ylabel('Income ($)')

# Subplot 2: Payment History Score
df.boxplot(column='Payment_History_Score', by='Creditworthy', ax=axes[0, 1])
axes[0, 1].set_title('Payment History Score')
axes[0, 1].set_xlabel('Creditworthy')
axes[0, 1].set_ylabel('Score (300-850)')

# Subplot 3: Previous Defaults
df.boxplot(column='Previous_Defaults', by='Creditworthy', ax=axes[0, 2])
axes[0, 2].set_title('Previous Defaults')
axes[0, 2].set_xlabel('Creditworthy')
axes[0, 2].set_ylabel('Count')

# Subplot 4: Loan Amount
df.boxplot(column='Loan_Amount', by='Creditworthy', ax=axes[1, 0])
axes[1, 0].set_title('Loan Amount')
axes[1, 0].set_xlabel('Creditworthy')
axes[1, 0].set_ylabel('Amount ($)')

# Subplot 5: Employment Years
df.boxplot(column='Employment_Years', by='Creditworthy', ax=axes[1, 1])
axes[1, 1].set_title('Employment Years')
axes[1, 1].set_xlabel('Creditworthy')
axes[1, 1].set_ylabel('Years')

# Subplot 6: Target Distribution
counts = df['Creditworthy'].value_counts()
axes[1, 2].bar(['Not Creditworthy\n(0)', 'Creditworthy\n(1)'], counts.values, color=['red', 'green'])
axes[1, 2].set_title('Creditworthy Distribution')
axes[1, 2].set_ylabel('Count')

plt.tight_layout()
plt.savefig('01_data_exploration.png', dpi=300, bbox_inches='tight')
print("✓ Saved visualization as '01_data_exploration.png'")

plt.show()

# ============================================================
# PART 7: KEY INSIGHTS
# ============================================================
print("\n[7] KEY INSIGHTS")
print("-"*70)
print("\n✓ Creditworthy people tend to have:")
print(f"  • Higher income (avg: ${df[df['Creditworthy']==1]['Income'].mean():,.0f})")
print(f"  • Fewer defaults (avg: {df[df['Creditworthy']==1]['Previous_Defaults'].mean():.1f})")
print(f"  • Better payment history (avg: {df[df['Creditworthy']==1]['Payment_History_Score'].mean():.0f})")
print(f"  • More savings (avg: ${df[df['Creditworthy']==1]['Savings_Account'].mean():,.0f})")

print("\n✓ Not creditworthy people have:")
print(f"  • Lower income (avg: ${df[df['Creditworthy']==0]['Income'].mean():,.0f})")
print(f"  • More defaults (avg: {df[df['Creditworthy']==0]['Previous_Defaults'].mean():.1f})")
print(f"  • Worse payment history (avg: {df[df['Creditworthy']==0]['Payment_History_Score'].mean():.0f})")
print(f"  • Less savings (avg: ${df[df['Creditworthy']==0]['Savings_Account'].mean():,.0f})")

print("\n" + "="*70)
print("✓✓✓ DATA EXPLORATION COMPLETE!")
print("="*70)
print("\nWhat you learned:")
print("  1. You have 1,000 records with 11 columns")
print("  2. About 60% are creditworthy, 40% are not")
print("  3. Top factors for creditworthiness:")
print(f"     - Payment History Score (correlation: {correlation['Payment_History_Score']:.4f})")
print(f"     - Income (correlation: {correlation['Income']:.4f})")
print(f"     - Previous Defaults (correlation: {correlation['Previous_Defaults']:.4f})")
print("  4. Visualization saved as '01_data_exploration.png'")
print("="*70 + "\n")