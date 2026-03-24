"""
Practice No.: 9
Title: Demonstrate Clustering Process using Simple K-Means
Subject: Data Mining (241AI003)
Dataset: Soybean (simulated) / Iris equivalent
"""

import pandas as pd
import numpy as np
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             adjusted_rand_score)
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# DATASET (Iris as Soybean equivalent)
# ─────────────────────────────────────────────
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['true_class'] = iris.target_names[iris.target]

print("=" * 60)
print("DATASET: Iris (equivalent to Soybean for clustering)")
print("=" * 60)
print(f"Instances : {len(df)}")
print(f"Attributes: {list(df.columns[:-1])}")
print(df.head(5).to_string())

# ─────────────────────────────────────────────
# STEP 1: FEATURE SELECTION & SCALING
# ─────────────────────────────────────────────
feature_cols = iris.feature_names
X = df[feature_cols].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("\n[Step 1] Features scaled using StandardScaler.")

# ─────────────────────────────────────────────
# STEP 2: CHOOSE K USING ELBOW METHOD
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 2: ELBOW METHOD (Optimal K)")
print("=" * 60)

inertia = []
K_range = range(2, 9)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertia.append(km.inertia_)
    print(f"  K={k}  Inertia={km.inertia_:.4f}")

# ─────────────────────────────────────────────
# STEP 3: RUN K-MEANS (K=3, Manhattan via workaround)
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 3: SIMPLE K-MEANS (K=3, EuclideanDistance)")
print("=" * 60)

K = 3
kmeans = KMeans(n_clusters=K, init='k-means++',
                max_iter=500, random_state=42, n_init=10)
kmeans.fit(X_scaled)
labels = kmeans.labels_
centroids_scaled = kmeans.cluster_centers_
centroids = scaler.inverse_transform(centroids_scaled)

print(f"  Number of iterations : {kmeans.n_iter_}")
print(f"  Sum of squared errors: {kmeans.inertia_:.4f}")

# ─────────────────────────────────────────────
# STEP 4: CLUSTER CENTROIDS
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 4: FINAL CLUSTER CENTROIDS")
print("=" * 60)

centroid_df = pd.DataFrame(centroids, columns=feature_cols)
centroid_df.index.name = 'Cluster'
print(centroid_df.round(4).to_string())

# ─────────────────────────────────────────────
# STEP 5: CLUSTER DISTRIBUTION
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 5: CLUSTERED INSTANCES")
print("=" * 60)

for i in range(K):
    count = np.sum(labels == i)
    pct   = count / len(labels) * 100
    print(f"  Cluster {i} : {count:3d} instances  ({pct:.1f}%)")

# ─────────────────────────────────────────────
# STEP 6: EVALUATION METRICS
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 6: EVALUATION METRICS")
print("=" * 60)

sil  = silhouette_score(X_scaled, labels)
dbi  = davies_bouldin_score(X_scaled, labels)
le   = LabelEncoder()
true = le.fit_transform(df['true_class'])
ari  = adjusted_rand_score(true, labels)

print(f"  Silhouette Score    : {sil:.4f}  (closer to 1 = better)")
print(f"  Davies-Bouldin Index: {dbi:.4f}  (lower = better)")
print(f"  Adjusted Rand Index : {ari:.4f}  (1 = perfect match)")

# ─────────────────────────────────────────────
# STEP 7: SIMILARITY & DISSIMILARITY ANALYSIS
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 7: SIMILARITY & DISSIMILARITY ANALYSIS")
print("=" * 60)

print("Within-cluster distances (avg Euclidean from centroid):")
for i in range(K):
    cluster_pts = X_scaled[labels == i]
    dists = np.sqrt(np.sum((cluster_pts - centroids_scaled[i]) ** 2, axis=1))
    print(f"  Cluster {i}: avg={dists.mean():.4f}  max={dists.max():.4f}")

print("\nInter-cluster centroid distances (Euclidean):")
for i in range(K):
    for j in range(i + 1, K):
        d = np.sqrt(np.sum((centroids_scaled[i] - centroids_scaled[j]) ** 2))
        print(f"  Cluster {i} vs Cluster {j}: {d:.4f}")

print("\nConclusion:")
print("K-Means clustering successfully grouped 150 iris instances into 3 clusters.")
print(f"  Silhouette: {sil:.4f}  |  ARI: {ari:.4f}")
print("Instances in same cluster → HIGH similarity | Different clusters → HIGH dissimilarity.")
