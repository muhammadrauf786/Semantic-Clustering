"""
Day 076 - Semantic Clustering
src/embedder.py

Generates local vector embeddings using sentence-transformers with CUDA/MPS acceleration support.
"""

import numpy as np
try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None

def compute_local_embeddings(texts: list, model_name: str = "all-MiniLM-L6-v2") -> np.ndarray:
    """
    Encodes text inputs locally using sentence-transformers.
    Returns ndarray of embeddings. Falls back to random vectors if library is missing.
    """
    if SentenceTransformer is None:
        # Mock embeddings for test environment / fallback
        print("⚠️ sentence-transformers library missing. Returning random vectors.")
        return np.random.rand(len(texts), 384)
        
    print(f"⚙️ Loading SentenceTransformer model: {model_name}...")
    model = SentenceTransformer(model_name)
    
    # Check GPU capabilities
    import torch
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"🚀 Running model on device: {device}")
    model = model.to(device)
    
    embeddings = model.encode(texts, show_progress_bar=True)
    return np.array(embeddings)
