"""
Day 076 - Semantic Clustering
src/cluster_engine.py

Applies K-Means clustering algorithm to group vector embeddings.
"""

import numpy as np
from sklearn.cluster import KMeans

def perform_kmeans_clustering(embeddings: np.ndarray, num_clusters: int = 5) -> np.ndarray:
    """Groups embeddings into discrete cluster IDs using Scikit-Learn KMeans."""
    if len(embeddings) < num_clusters:
        num_clusters = len(embeddings)
        
    kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init="auto")
    cluster_labels = kmeans.fit_predict(embeddings)
    return cluster_labels
