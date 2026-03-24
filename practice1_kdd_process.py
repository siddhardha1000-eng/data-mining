"""
Practice No.: 1
Title: Illustrate KDD Process and explore Data Mining concepts
         (WEKA/KNIME equivalent in Python)
Subject: Data Mining (241AI003)
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# KDD STAGE 1: DATA SELECTION
# ─────────────────────────────────────────────
print("=" * 60)
print("KDD STAGE 1: DATA SELECTION")
print("=" * 60)

# Using a built-in sample dataset (Iris equivalent)
from sklearn.datasets import load_iris
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['class'] = iris.target_names[iris.target]

print(f"Dataset loaded: Iris")
print(f"Total instances : {df.shape[0]}")
print(f"Total attributes: {df.shape[1]}")
print(df.head())

# ─────────────────────────────────────────────
# KDD STAGE 2: DATA PREPROCESSING (Cleaning)
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("KDD STAGE 2: DATA PREPROCESSING")
print("=" * 60)

# Check missing values
print(f"Missing values:\n{df.isnull().sum()}")

# Remove duplicates
before = len(df)
df = df.drop_duplicates()
print(f"Duplicates removed: {before - len(df)}")

# ─────────────────────────────────────────────
# KDD STAGE 3: DATA TRANSFORMATION
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("KDD STAGE 3: DATA TRANSFORMATION")
print("=" * 60)

numeric_cols = iris.feature_names
scaler = StandardScaler()
df_scaled = df.copy()
df_scaled[numeric_cols] = scaler.fit_transform(df[numeric_cols])
print("Normalization (StandardScaler) applied.")
print(df_scaled[numeric_cols].describe().round(3))

# ─────────────────────────────────────────────
# KDD STAGE 4: DATA MINING
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("KDD STAGE 4: DATA MINING")
print("=" * 60)

# Classification
le = LabelEncoder()
df['label'] = le.fit_transform(df['class'])
X = df[numeric_cols]
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
clf = DecisionTreeClassifier(random_state=42)
clf.fit(X_train, y_train)
acc = accuracy_score(y_test, clf.predict(X_test))
print(f"Classification (Decision Tree) Accuracy: {acc * 100:.2f}%")

# Clustering
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
clusters = kmeans.fit_predict(df_scaled[numeric_cols])
print(f"Clustering (K-Means, k=3): Cluster distribution: {np.bincount(clusters).tolist()}")

# ─────────────────────────────────────────────
# KDD STAGE 5: PATTERN EVALUATION
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("KDD STAGE 5: PATTERN EVALUATION")
print("=" * 60)
print(f"Model Accuracy     : {acc * 100:.2f}%")
print(f"Inertia (KMeans)   : {kmeans.inertia_:.4f}")

# ─────────────────────────────────────────────
# KDD STAGE 6: KNOWLEDGE PRESENTATION
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("KDD STAGE 6: KNOWLEDGE PRESENTATION")
print("=" * 60)
print("Feature Importances (Decision Tree):")
for feat, imp in zip(numeric_cols, clf.feature_importances_):
    print(f"  {feat:<35}: {imp:.4f}")

print("\nConclusion:")
print("The KDD process successfully extracted knowledge from the Iris dataset.")
print("Classification accuracy achieved:", round(acc * 100, 2), "%")
