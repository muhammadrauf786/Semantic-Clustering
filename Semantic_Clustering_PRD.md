# Product Requirements Document (PRD)

**Project Title:** Day 076 - Semantic Clustering
**Category:** Python & Pandas - AI Data Engineering
**Target Audience:** Data Scientists, Customer Support Managers.

## 1. Executive Summary & Objective
The "Semantic Clustering" tool takes thousands of unstructured customer support tickets (e.g., "My screen is broken", "Display cracked", "I dropped my phone and the glass shattered") and mathematically groups them into distinct semantic clusters using embeddings, helping businesses identify their most frequent issues without manually reading each ticket.

## 2. Core Features & Capabilities
- **Local Embeddings:** Uses `sentence-transformers` locally to turn text into vector embeddings without API costs.
- **K-Means / HDBSCAN:** Applies clustering algorithms to group similar vectors.
- **AI Cluster Naming:** Passes a sample of texts from each cluster to an LLM to generate a human-readable cluster name (e.g., "Cluster 1 -> Hardware/Screen Damage").

## 3. Technical Specifications & Architecture
- **Language:** Python 3.9+
- **Paradigm:** ML Clustering Pipeline.
- **Argument Parsing:** `click`.
- **Dependencies:** `python-dotenv`, `openai`, `pandas`, `scikit-learn`, `sentence-transformers`.

### 3.1 Required Directory Structure
```text
Day_076_Semantic_Clustering/
├── Day_076_Semantic_Clustering_PRD.md
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
├── src/
│   ├── __init__.py
│   ├── embedder.py
│   ├── cluster_engine.py
│   └── ai_namer.py
└── tests/
    ├── __init__.py
    └── test_clustering.py
```

## 4. Organic Git & Anti-Bot Strategy
- **README Style:** "Machine Learning" style. Emphasizes cost savings of local embeddings.
- **Commit Strategy (Backdating Script):**
  - **Commit 1:** Message: `Init Semantic Clustering repo`.
  - **Commit 2:** Message: `Add HuggingFace local embedding generation`.
  - **Commit 3:** Message: `Add K-Means clustering and LLM cluster naming`.

## 5. Security & Edge Cases
- **Hardware Limitations:** Generating embeddings for 100k rows on a CPU is slow. The script must detect if CUDA/MPS (GPU) is available and utilize it, otherwise fallback to CPU with a progress bar.
