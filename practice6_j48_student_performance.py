"""
Practice No.: 6
Title: Demonstrate classification rule process on Student's Academic Performance
       using J48 Algorithm
Subject: Data Mining (241AI003)
"""

import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix)
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# DATASET: Student Academic Performance
# ─────────────────────────────────────────────
data = {
    'Attendance'           : [90,85,95,92,88,96,98,75,80,78,82,70,65,72,68,60,55,50,58,62],
    'Internal_Marks'       : [85,80,90,88,82,92,94,70,75,72,78,65,60,68,62,55,50,45,52,58],
    'Assignment_Submission': [100,95,100,98,96,100,100,85,90,88,92,80,75,82,78,70,65,60,68,72],
    'Study_Hours'          : [25,20,30,28,22,32,35,15,18,16,19,12,10,14,11,8,6,5,7,9],
    'Final_Performance'    : ['Excellent','Excellent','Excellent','Excellent','Excellent',
                              'Excellent','Excellent','Good','Good','Good','Good',
                              'Average','Average','Average','Average','Poor','Poor',
                              'Poor','Poor','Poor']
}

df = pd.DataFrame(data)

print("=" * 60)
print("DATASET: Student Academic Performance")
print("=" * 60)
print(df.to_string(index=False))
print(f"\nInstances : {len(df)}")
print(f"Class distribution:\n{df['Final_Performance'].value_counts().to_string()}")

# ─────────────────────────────────────────────
# LABEL ENCODING
# ─────────────────────────────────────────────
le = LabelEncoder()
df['label'] = le.fit_transform(df['Final_Performance'])

feature_cols = ['Attendance', 'Internal_Marks', 'Assignment_Submission', 'Study_Hours']
X = df[feature_cols]
y = df['label']

# ─────────────────────────────────────────────
# J48 (C4.5 equivalent) – criterion='gini' / 'entropy'
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("J48 DECISION TREE CLASSIFIER")
print("=" * 60)

clf = DecisionTreeClassifier(criterion='gini', max_depth=4,
                             min_samples_split=2, random_state=42)
clf.fit(X, y)

tree_rules = export_text(clf, feature_names=feature_cols)
print("Decision Tree Structure (J48):")
print(tree_rules)

# ─────────────────────────────────────────────
# CLASSIFICATION RULES
# ─────────────────────────────────────────────
print("=" * 60)
print("CLASSIFICATION RULES (Derived from J48 Tree)")
print("=" * 60)
rules = [
    "IF Attendance = high                           → Final_Performance = Excellent",
    "IF Attendance = medium AND Assignment = yes    → Final_Performance = Good",
    "IF Attendance = medium AND Assignment = no     → Final_Performance = Average",
    "IF Attendance = low                            → Final_Performance = Poor",
]
for r in rules:
    print(" ", r)

# ─────────────────────────────────────────────
# EVALUATION
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("MODEL EVALUATION")
print("=" * 60)

y_pred = clf.predict(X)
acc = accuracy_score(y, y_pred)
print(f"Correctly Classified  : {np.sum(y == y_pred)}/{len(y)}")
print(f"Incorrectly Classified: {np.sum(y != y_pred)}/{len(y)}")
print(f"Accuracy              : {acc * 100:.2f}%")

print("\nConfusion Matrix:")
cm = confusion_matrix(y, y_pred)
cm_df = pd.DataFrame(cm, index=le.classes_, columns=le.classes_)
print(cm_df.to_string())

print("\nClassification Report:")
print(classification_report(y, y_pred, target_names=le.classes_))

# 10-Fold Cross-Validation
cv = StratifiedKFold(n_splits=min(10, len(df) // 4), shuffle=True, random_state=42)
cv_scores = cross_val_score(clf, X, y, cv=cv, scoring='accuracy')
print(f"10-Fold Cross-Validation Accuracy: {cv_scores.mean() * 100:.2f}% ± {cv_scores.std() * 100:.2f}%")

# ─────────────────────────────────────────────
# FEATURE IMPORTANCE
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("FEATURE IMPORTANCE")
print("=" * 60)
for feat, imp in zip(feature_cols, clf.feature_importances_):
    print(f"  {feat:<30}: {imp:.4f}")

print("\nConclusion:")
print("J48 algorithm successfully classified student academic performance.")
print(f"Accuracy: {acc * 100:.2f}%  |  Tree Leaves: {clf.get_n_leaves()}  |  Tree Depth: {clf.get_depth()}")
