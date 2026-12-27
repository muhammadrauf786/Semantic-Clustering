# Semantic Clustering: Tickets Grouped by Meaning

A command line sketch that embeds support tickets locally, groups them with K-Means, names each group with a language model, and writes the dataset back with cluster columns.

Write-up with honest limits: https://muhammadrauf.com/semantic-clustering-cluster-support-tickets/

## Honest scope

- Credit: local MiniLM embeddings with GPU detection and progress bar, fixed K-Means seed, naming is the only hosted call, distribution summary printed.
- If sentence-transformers is missing, embeddings silently become unseeded random vectors. Verified identical tickets get different vectors and the same ticket differs between runs. Output still celebrates, no random run marker in the file.
- Without an API key every cluster is named Miscellaneous Group, verified three clusters one shared name. API failure returns General Cluster. Duplicate names never checked, four word limit never validated.
- No help choosing k, default five, no silhouette or quality metric. HDBSCAN promised in the plan, absent. Every ticket forced into a group, no outlier path. Embeddings not normalised.
- Verified zero clusters and empty dataset crash in the engine. More clusters than rows silently caps the engine while naming walks the original count.
- Naming samples are the first five rows per cluster, order biased, centre nearest tickets never computed. Raw ticket text sent for naming, no redaction or review.
- Verified missing values embed as the word nan. Long tickets truncate silently, duplicates re-embedded, English centric model with no language warning.
- Verified missing column returns data unchanged, output is written and celebrated, then the summary crashes. Output overwrites silently, input included. Non CSV assumed JSON.
- Tests cannot import as committed, verified relative import failure, suite not run in this check. README and licence were empty files.

## Installation

```bash
git clone https://github.com/muhammadrauf786/Semantic-Clustering.git
cd Semantic-Clustering
pip install -r requirements.txt
# Create a .env file with OPENAI_API_KEY, then:
python -m src.ai_namer tickets.csv --col Ticket_Text --clusters 8
```

## Usage

Use it to explore ticket themes, never as an unexamined leadership report. Confirm the embedding library installed, check the names are distinct, and inspect sample tickets per group before trusting the counts.

## Testing

Syntax checks passed on all five Python files on 28 December 2026. The embedding fallback was executed directly, identical tickets and repeated calls. The workflow was executed with stubbed model, command line and clustering dependencies, covering no key naming, missing column, more clusters than rows, zero clusters, empty dataset, missing values. Existing tests not run, import style fails as committed, pytest scikit-learn click sentence-transformers not installed. No live model called, no embedding model downloaded.

## Build order

1. Refuse to run when the embedding library is missing.
2. Label or refuse naming without an API key.
3. Help choose k, report a quality score.
4. Add an outlier or noise path for odd tickets.
5. Sample centre nearest tickets for naming.
6. Redact names, orders and contacts before naming.
7. Deduplicate cluster names before writing.
8. Validate column, k and empty data before writing.
9. Handle missing, duplicate and long tickets honestly.
10. Align clusters across runs for trend reporting.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Keep failure behaviour explicit in any change.

## License

MIT, see [LICENSE](LICENSE).
