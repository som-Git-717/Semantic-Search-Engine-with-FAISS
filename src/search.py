import faiss
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
import time
import argparse
import sys

def load_resources(index_path="data/faiss.index", metadata_path="data/metadata.pkl"):
    print("Loading resources...")
    try:
        index = faiss.read_index(index_path)
        with open(metadata_path, 'rb') as f:
            metadata = pickle.load(f)
        model = SentenceTransformer('all-MiniLM-L6-v2')
        return index, metadata, model
    except Exception as e:
        print(f"Error loading resources: {e}")
        sys.exit(1)

def search(query, index, model, metadata, k=5):
    start_time = time.time()
    
    # Encode query
    query_vector = model.encode([query], convert_to_numpy=True)
    faiss.normalize_L2(query_vector)
    
    # Search
    distances, indices = index.search(query_vector, k)
    
    latency = (time.time() - start_time) * 1000 # ms
    
    results = []
    for i, idx in enumerate(indices[0]):
        if idx != -1:
            item = metadata.iloc[idx]
            results.append({
                'text': item['text'],
                'score': distances[0][i]
            })
            
    return results, latency

def main():
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    parser.add_argument("--query", type=str, help="Single query string")
    parser.add_argument("--interactive", action="store_true", default=True, help="Interactive mode")
    args = parser.parse_args()

    index, metadata, model = load_resources()
    
    # Configure nprobe (number of clusters to search)
    index.nprobe = 10 

    if args.query:
        results, latency = search(args.query, index, model, metadata)
        print(f"\nQuery: {args.query}")
        print(f"Latency: {latency:.2f} ms")
        print("-" * 50)
        for i, res in enumerate(results):
            print(f"{i+1}. [Score: {res['score']:.4f}] {res['text'][:200]}...")
            
    else:
        print("\n=== Semantic Search Engine (Type 'exit' to quit) ===")
        while True:
            query = input("\nEnter query: ")
            if query.lower() in ['exit', 'quit']:
                break
            
            if not query.strip():
                continue
                
            results, latency = search(query, index, model, metadata)
            
            print(f"Found {len(results)} results in {latency:.2f} ms")
            print("-" * 50)
            for i, res in enumerate(results):
                print(f"{i+1}. [Score: {res['score']:.4f}] {res['text'][:200]}...")

if __name__ == "__main__":
    main()