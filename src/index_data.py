import pandas as pd
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import pickle
import time
import os

def build_index(data_path="data/corpus.csv", index_path="data/faiss.index", metadata_path="data/metadata.pkl"):
    print("Loading data...")
    df = pd.read_csv(data_path)
    sentences = df['text'].tolist()
    
    print("Loading model...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    print("Encoding sentences...")
    start_time = time.time()
    embeddings = model.encode(sentences, convert_to_numpy=True, show_progress_bar=True)
    
    faiss.normalize_L2(embeddings)
    
    embedding_dim = embeddings.shape[1]
    n_samples = embeddings.shape[0]
    
    print(f"Building FAISS index (Dimension: {embedding_dim}, Samples: {n_samples})...")
    
    nlist = int(np.sqrt(n_samples))
    quantizer = faiss.IndexFlatIP(embedding_dim)
    index = faiss.IndexIVFFlat(quantizer, embedding_dim, nlist, faiss.METRIC_INNER_PRODUCT)
    
    print(f"Training index with nlist={nlist}...")
    index.train(embeddings)
    
    print("Adding vectors to index...")
    index.add(embeddings)
    
    indexing_time = time.time() - start_time
    print(f"Indexing completed in {indexing_time:.2f} seconds.")
    
    print(f"Saving index to {index_path}...")
    faiss.write_index(index, index_path)
    
    print(f"Saving metadata to {metadata_path}...")
    with open(metadata_path, 'wb') as f:
        pickle.dump(df, f)
        
    print("Done.")

if __name__ == "__main__":
    if not os.path.exists("data"):
        os.makedirs("data")
    build_index()