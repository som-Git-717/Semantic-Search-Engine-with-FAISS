import pandas as pd
from datasets import load_dataset
import os

def prepare_data(output_path="data/corpus.csv", num_samples=10000):
    print(f"Loading AG News dataset...")
    try:
        dataset = load_dataset("ag_news", split="train")
        
        print(f"Selecting {num_samples} samples...")
        subset = dataset.select(range(min(len(dataset), num_samples)))
        
        df = pd.DataFrame(subset)
        
        print(f"Columns found: {df.columns}")
        
        print(f"Saving to {output_path}...")
        df.to_csv(output_path, index=False)
        print("Data preparation complete.")
        
    except Exception as e:
        print(f"Error preparing data: {e}")

if __name__ == "__main__":
    if not os.path.exists("data"):
        os.makedirs("data")
    prepare_data()