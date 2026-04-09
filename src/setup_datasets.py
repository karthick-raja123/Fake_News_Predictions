"""
Dataset Download & Setup Guide for LIAR, ISOT, and FakeNewsNet

This script provides instructions and automated setup for obtaining the datasets.
"""

import os
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"


def print_setup_guide():
    """Print step-by-step setup instructions."""
    print("\n" + "="*80)
    print("FAKE NEWS DATASETS - DOWNLOAD & SETUP GUIDE")
    print("="*80)
    
    print("""
DATASET 1: LIAR Dataset (~13K samples)
─────────────────────────────────────
Source: UCSB (University of California, Santa Barbara)
Size: ~1.5 MB
Samples: 12,836 fact-checking statements
Distribution: 
  - false, pants_fire: 6,034 (47%)
  - mostly_true: 4,068 (32%)
  - barely_true, half_true: 2,734 (21%)

DOWNLOAD OPTIONS:
a) Direct download:
   https://www.cs.ucsb.edu/~william/data/liar_dataset.zip
   
b) Extract to: data/raw/liar_dataset/
   Directory structure should be:
   ├── train.tsv
   ├── val.tsv
   └── test.tsv

SETUP COMMAND (Linux/Mac):
  cd data/raw
  wget https://www.cs.ucsb.edu/~william/data/liar_dataset.zip
  unzip liar_dataset.zip


DATASET 2: ISOT Fake and Real News Dataset (~80K samples)
──────────────────────────────────────────────────────────
Source: Kaggle
Size: ~100 MB
Samples: ~82,000 total (51,387 fake + 30,614 real)

DOWNLOAD OPTIONS:
a) Kaggle API (recommended):
   pip install kaggle
   kaggle datasets download -d mrisdal/fake-news
   
b) Manual download:
   https://www.kaggle.com/datasets/mrisdal/fake-news
   
c) Extract to: data/raw/ISOT/
   Directory structure should be:
   ├── fake_news.csv
   └── real_news.csv
   
   OR (if different structure):
   ├── Fake.csv
   └── True.csv


DATASET 3: FakeNewsNet (~40K+ samples per source)
────────────────────────────────────────────────
Source: GitHub (KaiDMML)
Size: ~500 MB
Samples: Multiple sources (PolitiFact, GossipCop, etc.)
Features: News metadata, credibility ratings, social context

DOWNLOAD OPTIONS:
a) Clone from GitHub:
   git clone https://github.com/KaiDMML/FakeNewsNet.git
   
b) Extract to: data/raw/fakenewsnet/
   Directory structure should be:
   ├── politifact/
   │   ├── news_id_1/
   │   │   └── news_content.json
   │   ├── news_id_2/
   │   └── ...
   ├── gossipcop/
   └── ...


EXPECTED OUTPUT
───────────────
After running: python merge_datasets.py

✓ data/processed/merged_fake_news_dataset.csv
  - Total: ~146K samples (combined from all 3)
  - Format: text, label, source
  - Labels: 0=Fake, 1=Real
  - Cleaned & deduplicated

✓ data/processed/merge_statistics.txt
  - Statistics and distribution metrics


""")


def setup_directories():
    """Create necessary directory structure."""
    print("\n" + "="*80)
    print("SETTING UP DIRECTORIES")
    print("="*80)
    
    dirs = [
        DATA_RAW_DIR,
        DATA_RAW_DIR / "liar_dataset",
        DATA_RAW_DIR / "ISOT",
        DATA_RAW_DIR / "fakenewsnet",
        PROJECT_ROOT / "data" / "processed",
    ]
    
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
        status = "✓ exists" if d.exists() else "✗ failed"
        print(f"  {status}: {d}")


def check_datasets():
    """Check which datasets are available."""
    print("\n" + "="*80)
    print("CHECKING DATASET AVAILABILITY")
    print("="*80)
    
    datasets = {
        "LIAR": DATA_RAW_DIR / "liar_dataset" / "train.tsv",
        "ISOT": DATA_RAW_DIR / "ISOT" / "fake_news.csv",
        "FakeNewsNet": DATA_RAW_DIR / "fakenewsnet",
    }
    
    found = []
    missing = []
    
    for name, path in datasets.items():
        if path.exists():
            print(f"  ✓ {name:15s}: FOUND")
            found.append(name)
        else:
            print(f"  ✗ {name:15s}: NOT FOUND")
            missing.append(name)
    
    print(f"\nFound: {len(found)}/3 datasets")
    if missing:
        print(f"Missing: {', '.join(missing)}")
    
    return len(found) > 0


def check_kaggle_auth():
    """Check if Kaggle credentials are set up."""
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    
    if kaggle_json.exists():
        print("\n  ✓ Kaggle authentication found")
        return True
    else:
        print("\n  ✗ Kaggle authentication not found")
        print("    Setup: https://github.com/Kaggle/kaggle-api#api-credentials")
        return False


def main():
    """Main setup workflow."""
    print("\n")
    print_setup_guide()
    setup_directories()
    
    print("\n" + "="*80)
    print("NEXT STEPS")
    print("="*80)
    
    if not check_datasets():
        print("""
1. Download at least ONE dataset:
   
   Option A - LIAR (Fastest, ~13K samples):
   $ cd data/raw
   $ wget https://www.cs.ucsb.edu/~william/data/liar_dataset.zip
   $ unzip liar_dataset.zip
   
   Option B - ISOT (Medium, ~80K samples):
   $ pip install kaggle
   $ kaggle datasets download -d mrisdal/fake-news
   $ mv fake-news/* data/raw/ISOT/
   
   Option C - FakeNewsNet (Largest, ~40K+ samples):
   $ git clone https://github.com/KaiDMML/FakeNewsNet.git
   $ cp -r FakeNewsNet/data/* data/raw/fakenewsnet/

2. Run the merge pipeline:
   $ python src/merge_datasets.py

3. Output will be saved to:
   data/processed/merged_fake_news_dataset.csv
""")
    else:
        print("""
Datasets found! Run the merge pipeline:
$ python src/merge_datasets.py
""")


if __name__ == "__main__":
    main()
