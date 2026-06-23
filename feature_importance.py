import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

print("\n" + "="*70)
print("STEP 8: FEATURE IMPORTANCE ANALYSIS")
print("="*70)

# ============================================================
# LOAD THE BEST MODEL (RANDOM FOREST)
# ============================================================

print("\n[1] LOADING RANDOM FOREST MODEL")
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

print(f"✓ Loaded {len(feature_names)} feature names:")
for i, feature in enumerate(feature_names, 1):
    print(f"  {i:2d}. {feature}")

# ============================================================
# EXTRACT FEATURE IMPORTANCE
# ============================================================

print("\n[3] EXTRACTING FEATURE IMPORTANCE")
print("-"*70)

# Get importance scores from model
importance_scores = rf_model.feature_importances_

print(f"✓ Extracted importance scores from all 100 trees")
print(f"  Each tree votes on which features are important")
print(f"  Final score: average across all trees")

# ============================================================
# CREATE FEATURE IMPORTANCE DATAFRAME
# ============================================================

print("\n[4] CREATING IMPORTANCE DATAFRAME")
print("-"*70)

feature_importance_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importance_scores,
    'Percentage': (importance_scores / importance_scores.sum()) * 100
}).sort_values('Importance', ascending=False)

print("✓ Feature importance calculated and sorted")
print(f"\nTop 10 Most Important Features:")
print("-"*70)
print(feature_importance_df[['Feature', 'Importance', 'Percentage']].head(10).to_string(index=False))

# ============================================================
# SHOW ALL FEATURES
# ============================================================

print(f"\n[5] ALL FEATURES RANKED BY IMPORTANCE")
print("-"*70)

print("\n" + "Feature".ljust(35) + "Importance".rjust(15) + "Percentage".rjust(15))
print("-"*65)

for idx, row in feature_importance_df.iterrows():
    bar_length = int(row['Percentage'] / 2)  # Scale to 50 chars max
    bar = "█" * bar_length
    print(f"{row['Feature']:<35} {row['Importance']:>15.6f} {row['Percentage']:>14.2f}% {bar}")

# ============================================================
# CATEGORIZE FEATURES
# ============================================================

print(f"\n[6] FEATURE IMPORTANCE CATEGORIES")
print("-"*70)

# Categorize by importance level
very_important = feature_importance_df[feature_importance_df['Percentage'] >= 8]
important = feature_importance_df[(feature_importance_df['Percentage'] >= 4) & 
                                  (feature_importance_df['Percentage'] < 8)]
moderate = feature_importance_df[(feature_importance_df['Percentage'] >= 2) & 
                                 (feature_importance_df['Percentage'] < 4)]
low = feature_importance_df[feature_importance_df['Percentage'] < 2]

print(f"\n🔴 VERY IMPORTANT (>8%):")
for idx, row in very_important.iterrows():
    print(f"   • {row['Feature']:<35} {row['Percentage']:>6.2f}%")

print(f"\n🟠 IMPORTANT (4-8%):")
for idx, row in important.iterrows():
    print(f"   • {row['Feature']:<35} {row['Percentage']:>6.2f}%")

print(f"\n🟡 MODERATE (2-4%):")
for idx, row in moderate.iterrows():
    print(f"   • {row['Feature']:<35} {row['Percentage']:>6.2f}%")

print(f"\n🟢 LOW (<2%):")
for idx, row in low.iterrows():
    print(f"   • {row['Feature']:<35} {row['Percentage']:>6.2f}%")

# ============================================================
# BUSINESS INSIGHTS
# ============================================================

print(f"\n[7] BUSINESS INSIGHTS")
print("-"*70)

top_feature = feature_importance_df.iloc[0]
top_3_features = feature_importance_df.head(3)

print(f"\nMost Important Feature: {top_feature['Feature']}")
print(f"  • Importance: {top_feature['Importance']:.6f}")
print(f"  • Percentage: {top_feature['Percentage']:.2f}%")
print(f"  • Interpretation: Model relies on this feature most for decisions")

print(f"\nTop 3 Features Combined:")
top_3_percentage = top_3_features['Percentage'].sum()
print(f"  • Together they account for {top_3_percentage:.2f}% of decisions")
print(f"  • Meaning: Just these 3 features drive most predictions")

top_5_percentage = feature_importance_df.head(5)['Percentage'].sum()
print(f"\nTop 5 Features Combined:")
print(f"  • Together they account for {top_5_percentage:.2f}% of decisions")

# ============================================================
# CREATE VISUALIZATIONS
# ============================================================

print(f"\n[8] CREATING VISUALIZATIONS")
print("-"*70)

# Figure 1: Top 10 Features Bar Chart
fig, ax = plt.subplots(figsize=(12, 6))

top_10 = feature_importance_df.head(10)
colors = plt.cm.RdYlGn_r(np.linspace(0.3, 0.7, len(top_10)))

bars = ax.barh(range(len(top_10)), top_10['Importance'], color=colors)

ax.set_yticks(range(len(top_10)))
ax.set_yticklabels(top_10['Feature'])
ax.set_xlabel('Importance Score', fontsize=12)
ax.set_ylabel('Feature', fontsize=12)
ax.set_title('Top 10 Most Important Features (Random Forest)', fontsize=14, fontweight='bold')
ax.invert_yaxis()

# Add value labels on bars
for i, (idx, row) in enumerate(top_10.iterrows()):
    ax.text(row['Importance'] + 0.002, i, f"{row['Percentage']:.1f}%", 
            va='center', fontsize=10)

plt.tight_layout()
plt.savefig('04_feature_importance_top10.png', dpi=300, bbox_inches='tight')
print("✓ Saved top 10 features as '04_feature_importance_top10.png'")
plt.close()

# Figure 2: All Features Bar Chart
fig, ax = plt.subplots(figsize=(12, 8))

colors_all = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(feature_importance_df)))

bars = ax.barh(range(len(feature_importance_df)), feature_importance_df['Importance'], color=colors_all)

ax.set_yticks(range(len(feature_importance_df)))
ax.set_yticklabels(feature_importance_df['Feature'], fontsize=9)
ax.set_xlabel('Importance Score', fontsize=12)
ax.set_ylabel('Feature', fontsize=12)
ax.set_title('All Features Ranked by Importance (Random Forest)', fontsize=14, fontweight='bold')
ax.invert_yaxis()

plt.tight_layout()
plt.savefig('04_feature_importance_all.png', dpi=300, bbox_inches='tight')
print("✓ Saved all features as '04_feature_importance_all.png'")
plt.close()

# Figure 3: Cumulative Importance
fig, ax = plt.subplots(figsize=(12, 6))

cumulative_importance = np.cumsum(feature_importance_df['Percentage'].values)

ax.plot(range(len(cumulative_importance)), cumulative_importance, 'b-o', linewidth=2, markersize=6)
ax.axhline(y=80, color='r', linestyle='--', label='80% threshold', linewidth=2)
ax.axhline(y=90, color='orange', linestyle='--', label='90% threshold', linewidth=2)

# Find how many features needed for 80%
features_for_80 = np.argmax(cumulative_importance >= 80) + 1
ax.axvline(x=features_for_80-1, color='r', linestyle=':', alpha=0.5)
ax.text(features_for_80-1, 75, f'{features_for_80} features\nfor 80%', fontsize=10)

ax.set_xlabel('Number of Features', fontsize=12)
ax.set_ylabel('Cumulative Importance (%)', fontsize=12)
ax.set_title('Cumulative Feature Importance', fontsize=14, fontweight='bold')
ax.set_ylim([0, 105])
ax.grid(True, alpha=0.3)
ax.legend(fontsize=11)

plt.tight_layout()
plt.savefig('04_feature_importance_cumulative.png', dpi=300, bbox_inches='tight')
print("✓ Saved cumulative importance as '04_feature_importance_cumulative.png'")
plt.close()

# Figure 4: Pie Chart of Top 8 Features
fig, ax = plt.subplots(figsize=(10, 8))

top_8 = feature_importance_df.head(8)
other_importance = feature_importance_df.iloc[8:]['Percentage'].sum()

plot_data = list(top_8['Percentage'].values) + [other_importance]
plot_labels = list(top_8['Feature'].values) + ['Others']

colors_pie = plt.cm.Set3(np.linspace(0, 1, len(plot_data)))

wedges, texts, autotexts = ax.pie(plot_data, labels=plot_labels, autopct='%1.1f%%',
                                    colors=colors_pie, startangle=90, textprops={'fontsize': 10})

ax.set_title('Feature Importance Distribution (Top 8 + Others)', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('04_feature_importance_pie.png', dpi=300, bbox_inches='tight')
print("✓ Saved pie chart as '04_feature_importance_pie.png'")
plt.close()

# ============================================================
# ACTIONABLE RECOMMENDATIONS
# ============================================================

print(f"\n[9] ACTIONABLE RECOMMENDATIONS")
print("-"*70)

print("\n1. FOR DATA COLLECTION:")
print(f"   Focus on collecting these features:")
for idx, row in feature_importance_df.head(5).iterrows():
    print(f"     • {row['Feature']} ({row['Percentage']:.1f}%)")
print(f"   These drive 80%+ of decisions. Ensure data quality here.")

print("\n2. FOR MODEL SIMPLIFICATION:")
print(f"   You could use just {features_for_80} features and get 80% importance:")
important_features = feature_importance_df.head(features_for_80)
for idx, row in important_features.iterrows():
    print(f"     • {row['Feature']}")

print("\n3. FOR BUSINESS DECISIONS:")
top_feature_name = top_feature['Feature']
print(f"   • {top_feature_name} is the strongest predictor")
print(f"   • Make sure this feature is:")
print(f"     - Collected accurately")
print(f"     - Updated regularly")
print(f"     - Free from bias")

print("\n4. FOR EXPLAINABILITY:")
print(f"   When explaining decisions to customers, focus on top 5 features:")
for idx, row in feature_importance_df.head(5).iterrows():
    print(f"     • {row['Feature']} ({row['Percentage']:.1f}%)")

# ============================================================
# SAVE FEATURE IMPORTANCE TO CSV
# ============================================================

print(f"\n[10] SAVING RESULTS")
print("-"*70)

feature_importance_df.to_csv('feature_importance_results.csv', index=False)
print("✓ Saved feature importance to 'feature_importance_results.csv'")

# ============================================================
# SUMMARY
# ============================================================

print("\n" + "="*70)
print("✓✓✓ FEATURE IMPORTANCE ANALYSIS COMPLETE!")
print("="*70)

print(f"\nKey Findings:")
print(f"  1. Most Important Feature: {top_feature['Feature']}")
print(f"     - Accounts for {top_feature['Percentage']:.2f}% of predictions")
print(f"\n  2. Top 3 Features Combined: {top_3_percentage:.2f}%")
print(f"     - Just 3 features drive most decisions")
print(f"\n  3. Top 5 Features Combined: {top_5_percentage:.2f}%")
print(f"     - 5 features cover most importance")
print(f"\n  4. Minimum Features for 80%: {features_for_80} features")
print(f"     - Could simplify model using just these")

print(f"\nFiles Generated:")
print(f"  • 04_feature_importance_top10.png - Top 10 features")
print(f"  • 04_feature_importance_all.png - All features ranked")
print(f"  • 04_feature_importance_cumulative.png - Cumulative importance")
print(f"  • 04_feature_importance_pie.png - Feature distribution")
print(f"  • feature_importance_results.csv - Full results table")
