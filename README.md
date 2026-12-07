# vector-demo

Small demos of text embeddings and semantic search, using the
[`all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
model from `sentence-transformers`. The model downloads on first run.

## Scripts

- `embed_demo.py` turns words into vectors (384 numbers each). It then shows
  that "car" is closer to "vehicle" than to "banana".
- `search_demo.py` ranks a few short documents by how closely their meaning
  matches a query, even when they share no words with it.

## Run

```sh
uv sync
uv run python -m vector_demo.embed_demo
uv run python -m vector_demo.search_demo
```
