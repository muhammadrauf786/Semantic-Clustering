import sys
import numpy as np
import pandas as pd
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cluster_engine import perform_kmeans_clustering
from ai_namer import semantic_clustering_workflow

def test_kmeans_engine():
    # 4 dummy embeddings with 3 dimensions
    embeddings = np.array([
        [1.0, 2.0, 3.0],
        [1.1, 2.1, 3.1],
        [9.0, 8.0, 7.0],
        [9.1, 8.1, 7.1]
    ])
    
    labels = perform_kmeans_clustering(embeddings, num_clusters=2)
    
    assert len(labels) == 4
    # Check that similar items grouped together
    assert labels[0] == labels[1]
    assert labels[2] == labels[3]
    assert labels[0] != labels[2]

def test_clustering_workflow_integration():
    df = pd.DataFrame({
        "Tickets": ["My screen is cracked", "Display broken", "Cannot login", "Auth failure"]
    })
    
    res = semantic_clustering_workflow(df, "Tickets", k=2)
    assert "Cluster_ID" in res.columns
    assert "Cluster_Name" in res.columns
    assert len(res["Cluster_Name"].dropna()) == 4
