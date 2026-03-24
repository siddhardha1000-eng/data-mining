"""
Practice No.: 3
Title: Apply Statistical Descriptions and Measures of Similarity and Dissimilarity
Subject: Data Mining (241AI003)
Dataset: Iris Dataset
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.metrics.pairwise import euclidean_distances, cosine_similarity
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# LOAD IRIS DATASET
# ─────────────────────────────────────────────
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['class'] = iris.target_names[iris.target]

print("=" * 60)
print("DATASET: IRIS")
print("=" * 60)
print(f"Instances : {df.shape[0]}")
print(f"Attributes: {df.shape[1]}")
print(df.head(5).to_string())

# ─────────────────────────────────────────────
# STATISTICAL DESCRIPTION
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STATISTICAL DESCRIPTION")
print("=" * 60)

numeric_cols = iris.feature_names
stats = df[numeric_cols].agg(['min', 'max', 'mean', 'std', 'median'])
stats.index = ['Minimum', 'Maximum', 'Mean', 'StdDev', 'Median']
print(stats.round(4).to_string())

print("\nAttribute-wise Details:")
for col in numeric_cols:
    print(f"\n  [{col}]")
    print(f"    Min    : {df[col].min():.4f}")
    print(f"    Max    : {df[col].max():.4f}")
    print(f"    Mean   : {df[col].mean():.4f}")
    print(f"    Std Dev: {df[col].std():.4f}")
    print(f"    Median : {df[col].median():.4f}")
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    print(f"    Q1     : {q1:.4f}  |  Q3: {q3:.4f}  |  IQR: {q3 - q1:.4f}")

# ─────────────────────────────────────────────
# SIMILARITY MEASURES
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("SIMILARITY MEASURES")
print("=" * 60)

X = df[numeric_cols].values

# Euclidean Distance between first 3 instances
print("\nEuclidean Distance (first 3 instances):")
for i in range(3):
    for j in range(i + 1, 3):
        dist = np.sqrt(np.sum((X[i] - X[j]) ** 2))
        print(f"  d(instance {i+1}, instance {j+1}) = {dist:.4f}")

# Cosine Similarity
print("\nCosine Similarity (first 3 instances):")
cos_sim = cosine_similarity(X[:3])
for i in range(3):
    for j in range(i + 1, 3):
        print(f"  cos_sim(instance {i+1}, instance {j+1}) = {cos_sim[i][j]:.4f}")

# Manhattan Distance
print("\nManhattan Distance (first 3 instances):")
for i in range(3):
    for j in range(i + 1, 3):
        dist = np.sum(np.abs(X[i] - X[j]))
        print(f"  manhattan(instance {i+1}, instance {j+1}) = {dist:.4f}")

# ─────────────────────────────────────────────
# CLUSTERING FOR SIMILARITY/DISSIMILARITY
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("K-MEANS CLUSTERING (k=3) – SIMILARITY ANALYSIS")
print("=" * 60)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
labels = kmeans.fit_predict(X_scaled)
centroids = scaler.inverse_transform(kmeans.cluster_centers_)

for i, c in enumerate(centroids):
    count = np.sum(labels == i)
    print(f"\nCluster {i} (n={count})  centroid:")
    for feat, val in zip(numeric_cols, c):
        print(f"  {feat:<35}: {val:.4f}")

# ─────────────────────────────────────────────
# DISSIMILARITY – INTER-CLUSTER DISTANCES
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("DISSIMILARITY – INTER-CLUSTER CENTROID DISTANCES")
print("=" * 60)

for i in range(3):
    for j in range(i + 1, 3):
        dist = np.sqrt(np.sum((centroids[i] - centroids[j]) ** 2))
        print(f"  Euclidean distance (Cluster {i} vs Cluster {j}) = {dist:.4f}")

print("\nConclusion:")
print("  - Instances within the same cluster → HIGH similarity (small distance)")
print("  - Instances across different clusters → HIGH dissimilarity (large distance)")
print("  - Euclidean distance successfully grouped similar Iris flowers into 3 clusters.")
