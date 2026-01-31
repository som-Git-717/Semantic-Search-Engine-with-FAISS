# Semantic Similarity Search Engine

This project implements a semantic search engine using `sentence-transformers` for embeddings and `FAISS` for efficient similarity search.

## Features
- **Dataset**: Uses the AG News dataset (10,000 samples).
- **Embeddings**: generated using `all-MiniLM-L6-v2` (384 dimensions).
- **Index**: FAISS IVF (Inverted File) index for approximate nearest neighbor search.
- **Metric**: Inner Product (Cosine Similarity).

## Setup

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Prepare Data**:
   Downloads the dataset and saves it to `data/corpus.csv`.
   ```bash
   python3 src/prepare_data.py
   ```

3. **Build Index**:
   Generates embeddings and creates the FAISS index.
   ```bash
   python3 src/index_data.py
   ```

## Usage

### CLI Search
You can run the search in interactive mode or for a single query.

**Single Query:**
```bash
python3 src/search.py --query "technology apple microsoft"
```

**Interactive Mode:**
```bash
python3 src/search.py
```

## Performance Metrics

- **Indexing Time**: ~8 seconds for 10,000 documents (including embedding generation on CPU).
- **Query Latency**: ~20-50ms (excluding model loading time, depending on hardware). First query might be slower due to JIT/caching.

## File Structure
- `src/prepare_data.py`: Data loading script.
- `src/index_data.py`: Embedding generation and indexing script.
- `src/search.py`: Search CLI.
- `data/`: Directory for storing dataset, index, and metadata.
