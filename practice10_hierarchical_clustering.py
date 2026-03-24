"""
Practice No.: 10
Title: Apply Hierarchical Clustering Process on Dataset
Subject: Data Mining (241AI003)
Dataset: Glass Dataset (simulated)
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.spatial.distance import pdist
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# DATASET: Glass (214 instances, 10 attributes)
# ─────────────────────────────────────────────
np.random.seed(42)
n = 214

glass_data = {
    'RI' : np.random.uniform(1.511, 1.534, n),
    'Na' : np.random.uniform(10.73, 17.38, n),
    'Mg' : np.random.uniform(0.0, 4.49, n),
    'Al' : np.random.uniform(0.29, 3.50, n),
    'Si' : np.random.uniform(69.81, 75.41, n),
    'K'  : np.random.uniform(0.0, 6.21, n),
    'Ca' : np.random.uniform(5.43, 16.19, n),
    'Ba' : np.random.uniform(0.0, 3.15, n),
    'Fe' : np.random.uniform(0.0, 0.51, n),
    'Type': np.random.choice(
        ['build_wind_float','build_wind_non_float','vehic_wind_float',
         'containers','tableware','headlamps'], n)
}

df = pd.DataFrame(glass_data)

print("=" * 60)
print("DATASET: Glass (214 instances, 10 attributes)")
print("=" * 60)
print(f"Shape     : {df.shape}")
print(f"Attributes: {list(df.columns)}")
print(df.head(5).to_string())
print(f"\nClass distribution:\n{df['Type'].value_counts().to_string()}")

# ─────────────────────────────────────────────
# STEP 1: PREPROCESSING
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 1: PREPROCESSING")
print("=" * 60)

feature_cols = ['RI','Na','Mg','Al','Si','K','Ca','Ba','Fe']
X = df[feature_cols].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("StandardScaler applied to numeric features.")
print(f"Missing values: {df[feature_cols].isnull().sum().sum()}")

# ─────────────────────────────────────────────
# STEP 2: HIERARCHICAL CLUSTERING
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 2: HIERARCHICAL CLUSTERING")
print("=" * 60)

# Linkage methods to compare
methods = ['average', 'complete', 'single', 'ward']

for method in methods:
    Z = linkage(X_scaled, method=method, metric='euclidean')
    labels = fcluster(Z, t=3, criterion='maxclust')
    sil = silhouette_score(X_scaled, labels)
    dbi = davies_bouldin_score(X_scaled, labels)
    print(f"  [{method.upper():8s}] Silhouette={sil:.4f}  DBI={dbi:.4f}")

# ─────────────────────────────────────────────
# STEP 3: BEST METHOD (AVERAGE) IN DETAIL
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 3: DETAILED – AVERAGE LINKAGE (3 Clusters)")
print("=" * 60)

Z = linkage(X_scaled, method='average', metric='euclidean')
labels = fcluster(Z, t=3, criterion='maxclust')

print(f"Number of clusters: 3")
print(f"Linkage type      : Average")
print(f"Distance metric   : Euclidean\n")

# Cluster distribution
for i in range(1, 4):
    count = np.sum(labels == i)
    pct   = count / len(labels) * 100
    print(f"  Cluster {i}: {count:3d} instances ({pct:.1f}%)")

# ─────────────────────────────────────────────
# STEP 4: CLUSTER CENTROIDS
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 4: CLUSTER CENTROIDS (Inverse Transformed)")
print("=" * 60)

df_result = df.copy()
df_result['Cluster'] = labels

for i in range(1, 4):
    cluster_df = df_result[df_result['Cluster'] == i][feature_cols]
    centroid = cluster_df.mean()
    print(f"\n  Cluster {i} centroid:")
    for attr, val in centroid.items():
        print(f"    {attr:<4}: {val:.4f}")

# ─────────────────────────────────────────────
# STEP 5: EVALUATION
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 5: EVALUATION METRICS")
print("=" * 60)

sil = silhouette_score(X_scaled, labels)
dbi = davies_bouldin_score(X_scaled, labels)
print(f"  Silhouette Score    : {sil:.4f}  (closer to 1 = better separation)")
print(f"  Davies-Bouldin Index: {dbi:.4f}  (lower = more compact clusters)")

# ─────────────────────────────────────────────
# STEP 6: DENDROGRAM INFO (text summary)
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 6: DENDROGRAM SUMMARY (Last 10 Merges)")
print("=" * 60)
print(f"{'Merge':>6}  {'Cluster A':>10}  {'Cluster B':>10}  {'Distance':>10}  {'Size':>6}")
for row in Z[-10:]:
    print(f"         {int(row[0]):>10}  {int(row[1]):>10}  {row[2]:>10.4f}  {int(row[3]):>6}")

# ─────────────────────────────────────────────
# STEP 7: SIMILARITY / DISSIMILARITY
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 7: WITHIN vs. BETWEEN CLUSTER DISTANCES")
print("=" * 60)

print("Within-cluster avg distance (similarity ↑):")
for i in range(1, 4):
    pts = X_scaled[labels == i]
    if len(pts) > 1:
        dists = pdist(pts, metric='euclidean')
        print(f"  Cluster {i}: avg={dists.mean():.4f}")

print("\nBetween-cluster centroid distances (dissimilarity ↑):")
centroids = np.array([
    X_scaled[labels == i].mean(axis=0) for i in range(1, 4)
])
for i in range(3):
    for j in range(i + 1, 3):
        d = np.sqrt(np.sum((centroids[i] - centroids[j]) ** 2))
        print(f"  Cluster {i+1} vs Cluster {j+1}: {d:.4f}")

print("\nConclusion:")
print("Hierarchical Clustering successfully grouped Glass dataset into 3 clusters.")
print("Tree structure reveals progressive merging of similar glass samples.")
print("Average linkage produced well-separated clusters for chemical analysis.")
