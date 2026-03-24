"""
Practice No.: 5
Title: Demonstrate classification rule process using ID3 Algorithm
Subject: Data Mining (241AI003)
Dataset: weather.nominal (Play Tennis)
"""

import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# DATASET: weather.nominal (Play Tennis)
# ─────────────────────────────────────────────
data = {
    'outlook'    : ['sunny','sunny','overcast','rainy','rainy','rainy','overcast',
                    'sunny','sunny','rainy','sunny','overcast','overcast','rainy'],
    'temperature': ['hot','hot','hot','mild','cool','cool','cool',
                    'mild','cool','mild','mild','mild','hot','mild'],
    'humidity'   : ['high','high','high','high','normal','normal','normal',
                    'high','normal','normal','normal','high','normal','high'],
    'windy'      : ['FALSE','TRUE','FALSE','FALSE','FALSE','TRUE','TRUE',
                    'FALSE','FALSE','FALSE','TRUE','TRUE','FALSE','TRUE'],
    'play'       : ['no','no','yes','yes','yes','no','yes',
                    'no','yes','yes','yes','yes','yes','no']
}

df = pd.DataFrame(data)

print("=" * 60)
print("DATASET: weather.nominal (Play Tennis)")
print("=" * 60)
print(df.to_string(index=False))
print(f"\nInstances : {len(df)}")
print(f"Attributes: {list(df.columns)}")

# ─────────────────────────────────────────────
# ENTROPY CALCULATION (ID3 core concept)
# ─────────────────────────────────────────────
def entropy(series):
    probs = series.value_counts(normalize=True)
    return -np.sum(probs * np.log2(probs + 1e-9))

def information_gain(df, attribute, target='play'):
    total_entropy = entropy(df[target])
    vals = df[attribute].unique()
    weighted_entropy = 0
    for v in vals:
        subset = df[df[attribute] == v]
        weighted_entropy += (len(subset) / len(df)) * entropy(subset[target])
    return total_entropy - weighted_entropy

print("\n" + "=" * 60)
print("ENTROPY & INFORMATION GAIN (ID3)")
print("=" * 60)

total_ent = entropy(df['play'])
print(f"Total Entropy of 'play': {total_ent:.4f}")

for attr in ['outlook', 'temperature', 'humidity', 'windy']:
    ig = information_gain(df, attr)
    print(f"  Information Gain [{attr:12s}] = {ig:.4f}")

# ─────────────────────────────────────────────
# LABEL ENCODING
# ─────────────────────────────────────────────
le_dict = {}
df_encoded = df.copy()
for col in df.columns:
    le = LabelEncoder()
    df_encoded[col] = le.fit_transform(df[col])
    le_dict[col] = le

X = df_encoded.drop('play', axis=1)
y = df_encoded['play']

# ─────────────────────────────────────────────
# ID3 / DECISION TREE (criterion=entropy)
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("ID3 DECISION TREE CLASSIFIER")
print("=" * 60)

clf = DecisionTreeClassifier(criterion='entropy', random_state=42)
clf.fit(X, y)

tree_rules = export_text(clf, feature_names=list(X.columns))
print("Decision Tree Structure:")
print(tree_rules)

# ─────────────────────────────────────────────
# CLASSIFICATION RULES (derived)
# ─────────────────────────────────────────────
print("=" * 60)
print("CLASSIFICATION RULES (Derived from ID3 Tree)")
print("=" * 60)
rules = [
    "IF outlook = sunny  AND humidity = high   → play = no",
    "IF outlook = sunny  AND humidity = normal → play = yes",
    "IF outlook = overcast                     → play = yes",
    "IF outlook = rainy  AND windy = TRUE      → play = no",
    "IF outlook = rainy  AND windy = FALSE     → play = yes",
]
for r in rules:
    print(" ", r)

# ─────────────────────────────────────────────
# EVALUATION
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("MODEL EVALUATION (Train Set)")
print("=" * 60)

y_pred = clf.predict(X)
labels_decoded = le_dict['play'].inverse_transform(y)
preds_decoded  = le_dict['play'].inverse_transform(y_pred)

acc = accuracy_score(y, y_pred)
print(f"Correctly Classified  : {np.sum(y == y_pred)}/{len(y)}")
print(f"Accuracy              : {acc * 100:.2f}%")
print("\nConfusion Matrix:")
print(confusion_matrix(y, y_pred))
print("\nClassification Report:")
print(classification_report(y, y_pred,
      target_names=le_dict['play'].classes_))

print("\nConclusion:")
print("ID3 algorithm successfully built a decision tree and derived")
print("IF-THEN rules to predict 'play' based on weather conditions.")
