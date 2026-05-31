import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import numpy as np
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (classification_report, confusion_matrix,
                              accuracy_score, ConfusionMatrixDisplay)
import warnings
warnings.filterwarnings('ignore')

print("=" * 55)
print("TASK 03 — Decision Tree Classifier")
print("Dataset: Bank Marketing (UCI)")
print("=" * 55)

# ── STEP 1: Load Dataset ─────────────────────────────────────────
df = pd.read_csv('bank-full.csv', sep=';')
print(f"\nSTEP 1: Dataset Loaded")
print(f"Rows: {df.shape[0]:,}  |  Columns: {df.shape[1]}")
print(f"Columns: {df.columns.tolist()}")

# ── STEP 2: Explore Data ─────────────────────────────────────────
print(f"\n{'='*55}")
print("STEP 2: Data Overview")
print(df.head())
print("\nData Types:")
print(df.dtypes)
print("\nMissing Values:", df.isnull().sum().sum(), "(none!)")
print("\nTarget Variable (y) Distribution:")
print(df['y'].value_counts())
yes_pct = (df['y'] == 'yes').mean() * 100
print(f"Purchase Rate: {yes_pct:.1f}%")

# ── STEP 3: Data Preprocessing ───────────────────────────────────
print(f"\n{'='*55}")
print("STEP 3: Preprocessing...")

df_encoded = df.copy()
le = LabelEncoder()
cat_cols = df.select_dtypes(include='object').columns
for col in cat_cols:
    df_encoded[col] = le.fit_transform(df_encoded[col])

X = df_encoded.drop('y', axis=1)
y = df_encoded['y']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print(f"Training samples: {len(X_train):,}")
print(f"Testing samples:  {len(X_test):,}")
print(f"Features used: {X.columns.tolist()}")

# ── STEP 4: Build Decision Tree ──────────────────────────────────
print(f"\n{'='*55}")
print("STEP 4: Training Decision Tree...")

dt = DecisionTreeClassifier(max_depth=5, random_state=42,
                             min_samples_split=50, min_samples_leaf=20)
dt.fit(X_train, y_train)
y_pred = dt.predict(X_test)

acc = accuracy_score(y_test, y_pred) * 100
print(f"✅ Model trained!")
print(f"Accuracy: {acc:.2f}%")
print(f"\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['No','Yes']))

# ── STEP 5: Feature Importance ───────────────────────────────────
print(f"\n{'='*55}")
print("STEP 5: Feature Importance")
feat_imp = pd.DataFrame({
    'Feature': X.columns,
    'Importance': dt.feature_importances_
}).sort_values('Importance', ascending=False)
print(feat_imp.to_string(index=False))

# ══════════════════════════════════════════════════════════════════
# CHARTS
# ══════════════════════════════════════════════════════════════════
sns.set_style("whitegrid")

# ── CHART 1: Target Distribution ─────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

counts = df['y'].value_counts()
axes[0].bar(['No (Did not buy)', 'Yes (Bought)'],
            [counts['no'], counts['yes']],
            color=['#e74c3c', '#2ecc71'], edgecolor='white', width=0.5)
axes[0].set_title('Target Variable Distribution', fontsize=13, fontweight='bold')
axes[0].set_ylabel('Number of Customers')
for i, v in enumerate([counts['no'], counts['yes']]):
    axes[0].text(i, v + 300, f'{v:,}\n({v/len(df)*100:.1f}%)',
                 ha='center', fontweight='bold')
axes[0].set_ylim(0, 48000)
axes[0].spines[['top','right']].set_visible(False)

job_survival = df.groupby('job')['y'].apply(lambda x: (x=='yes').mean()*100).sort_values(ascending=True)
axes[1].barh(job_survival.index, job_survival.values, color='#3498db', edgecolor='white')
axes[1].set_title('Purchase Rate by Job Type', fontsize=13, fontweight='bold')
axes[1].set_xlabel('Purchase Rate (%)')
axes[1].spines[['top','right']].set_visible(False)

plt.tight_layout()
plt.savefig('chart1_target_distribution.png', dpi=150)
plt.close()
print("\n✅ Chart 1 saved: Target Distribution")

# ── CHART 2: Feature Importance ──────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 6))
top_features = feat_imp.head(10)
colors = ['#e74c3c' if i == 0 else '#3498db' for i in range(len(top_features))]
bars = ax.barh(top_features['Feature'][::-1],
               top_features['Importance'][::-1],
               color=colors[::-1], edgecolor='white')
ax.set_title('Top 10 Feature Importances — Decision Tree',
             fontsize=14, fontweight='bold')
ax.set_xlabel('Importance Score')
ax.spines[['top','right']].set_visible(False)
for bar, val in zip(bars, top_features['Importance'][::-1]):
    ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2,
            f'{val:.3f}', va='center', fontsize=9)
plt.tight_layout()
plt.savefig('chart2_feature_importance.png', dpi=150)
plt.close()
print("✅ Chart 2 saved: Feature Importance")

# ── CHART 3: Confusion Matrix ─────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                               display_labels=['No', 'Yes'])
disp.plot(ax=axes[0], colorbar=False, cmap='Blues')
axes[0].set_title(f'Confusion Matrix\n(Accuracy: {acc:.1f}%)',
                  fontsize=13, fontweight='bold')

report = classification_report(y_test, y_pred,
                                target_names=['No','Yes'],
                                output_dict=True)
metrics_df = pd.DataFrame(report).transpose().iloc[:2][['precision','recall','f1-score']]
metrics_df.plot(kind='bar', ax=axes[1],
                color=['#3498db','#2ecc71','#e74c3c'], edgecolor='white')
axes[1].set_title('Precision / Recall / F1-Score', fontsize=13, fontweight='bold')
axes[1].set_ylabel('Score')
axes[1].set_xticklabels(['No','Yes'], rotation=0)
axes[1].set_ylim(0, 1.1)
axes[1].legend(loc='lower right')
axes[1].spines[['top','right']].set_visible(False)

plt.tight_layout()
plt.savefig('chart3_confusion_matrix.png', dpi=150)
plt.close()
print("✅ Chart 3 saved: Confusion Matrix")

# ── CHART 4: Decision Tree Visualization ─────────────────────────
fig, ax = plt.subplots(figsize=(20, 10))
plot_tree(dt, feature_names=X.columns, class_names=['No','Yes'],
          filled=True, rounded=True, fontsize=8,
          max_depth=3, ax=ax,
          impurity=False, proportion=False)
ax.set_title('Decision Tree Visualization (Max Depth 3)',
             fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig('chart4_decision_tree.png', dpi=120, bbox_inches='tight')
plt.close()
print("✅ Chart 4 saved: Decision Tree")

# ── CHART 5: Age & Balance vs Purchase ───────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

df['purchased'] = df['y'].map({'yes': 'Yes', 'no': 'No'})
axes[0].hist(df[df['purchased']=='No']['age'], bins=30,
             alpha=0.7, color='#e74c3c', label='No')
axes[0].hist(df[df['purchased']=='Yes']['age'], bins=30,
             alpha=0.7, color='#2ecc71', label='Yes')
axes[0].set_title('Age Distribution by Purchase Decision',
                  fontsize=13, fontweight='bold')
axes[0].set_xlabel('Age')
axes[0].set_ylabel('Count')
axes[0].legend()
axes[0].spines[['top','right']].set_visible(False)

balance_clip = df.copy()
balance_clip['balance'] = balance_clip['balance'].clip(-1000, 5000)
axes[1].hist(balance_clip[balance_clip['purchased']=='No']['balance'],
             bins=40, alpha=0.7, color='#e74c3c', label='No')
axes[1].hist(balance_clip[balance_clip['purchased']=='Yes']['balance'],
             bins=40, alpha=0.7, color='#2ecc71', label='Yes')
axes[1].set_title('Account Balance by Purchase Decision',
                  fontsize=13, fontweight='bold')
axes[1].set_xlabel('Balance (€)')
axes[1].set_ylabel('Count')
axes[1].legend()
axes[1].spines[['top','right']].set_visible(False)

plt.tight_layout()
plt.savefig('chart5_age_balance.png', dpi=150)
plt.close()
print("✅ Chart 5 saved: Age & Balance")

print(f"\n{'='*55}")
print(f"✅ ALL DONE! Model Accuracy: {acc:.2f}%")
print(f"5 charts saved in your folder.")
print("=" * 55)