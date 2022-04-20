"""
Day 076 - Semantic Clustering
src/ai_namer.py

Queries OpenAI with sample texts from each cluster to generate human-readable category names.
CLI entry point.
"""

import os
import sys
import json
import click
import pandas as pd
from pathlib import Path
import openai
from dotenv import load_dotenv

from .embedder import compute_local_embeddings
from .cluster_engine import perform_kmeans_clustering

load_dotenv()

def generate_cluster_name(samples: list) -> str:
    """Sends a sample list of texts from a cluster to OpenAI to deduce a group category name."""
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        return "Miscellaneous Group"
        
    client = openai.OpenAI(api_key=key)
    
    system_prompt = (
        "You are an expert Data Labeling Assistant.\n"
        "Examine the list of texts from a single semantic cluster.\n"
        "Formulate a concise, descriptive category title representing these items (e.g., 'Hardware/Screen Issues' or 'Billing/Refunds').\n"
        "Return ONLY the category name, max 4 words."
    )
    
    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(samples)}
            ],
            temperature=0.1,
            max_tokens=20
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"⚠️ OpenAI cluster naming failed: {e}")
        return "General Cluster"

def semantic_clustering_workflow(df: pd.DataFrame, col: str, k: int) -> pd.DataFrame:
    """Runs complete clustering workflow and assigns AI generated category names."""
    df = df.copy()
    if col not in df.columns:
        print(f"❌ Column '{col}' not in DataFrame.")
        return df
        
    texts = df[col].astype(str).tolist()
    
    # Compute embeddings
    embeddings = compute_local_embeddings(texts)
    
    # Run K-Means
    cluster_ids = perform_kmeans_clustering(embeddings, k)
    df["Cluster_ID"] = cluster_ids
    
    # Generate names for each cluster
    cluster_names = {}
    for cid in range(k):
        # Sample up to 5 items from cluster
        cluster_samples = df[df["Cluster_ID"] == cid][col].head(5).tolist()
        if cluster_samples:
            name = generate_cluster_name(cluster_samples)
            cluster_names[cid] = name
        else:
            cluster_names[cid] = "Empty Category"
            
    df["Cluster_Name"] = df["Cluster_ID"].map(cluster_names)
    return df

@click.command()
@click.argument("file", type=click.Path(exists=True))
@click.option("--col", "-c", required=True, help="Text column to cluster semantically.")
@click.option("--clusters", "-k", type=int, default=5, help="Number of clusters (k).")
@click.option("--output", "-o", type=click.Path(), default="clustered_dataset.csv", help="Output CSV path.")
def main(file, col, clusters, output):
    """Semantic Clustering - Groups text semantically using local embeddings and AI naming."""
    click.echo(f"📂 Loading dataset: {file}...")
    df = pd.read_csv(file) if Path(file).suffix.lower() == ".csv" else pd.read_json(file)
    
    click.echo(f"⚙️ Running semantic clustering pipeline (k={clusters})...")
    result_df = semantic_clustering_workflow(df, col, clusters)
    
    result_df.to_csv(output, index=False)
    click.secho(f"\n🎉 Clustering complete! Output dataset saved to: {output}", fg="green", bold=True)
    
    # Print cluster distribution stats
    click.echo("\n📋 Cluster Distribution Summary:")
    print(result_df["Cluster_Name"].value_counts())

if __name__ == "__main__":
    main()
