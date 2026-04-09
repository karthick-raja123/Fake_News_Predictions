"""
Data Engineering Pipeline: Combine LIAR, ISOT, and FakeNewsNet datasets

Standardizes columns, converts labels to binary, removes duplicates, and creates
a clean merged dataset for model training.

Datasets:
- LIAR: https://www.cs.ucsb.edu/~william/data/liar_dataset.zip (~12.8K samples)
- ISOT: https://www.kaggle.com/datasets/mrisdal/fake-news (80K samples)
- FakeNewsNet: https://github.com/KaiDMML/FakeNewsNet (40K+ samples)
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# Paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MERGED_OUTPUT = DATA_PROCESSED_DIR / "merged_fake_news_dataset.csv"


def load_liar_dataset(csv_path: Path) -> pd.DataFrame | None:
    """
    Load LIAR dataset.
    
    LIAR columns: statement_id, statement, subject, speaker, speaker_job, 
                  state, party, barely_true, false, half_true, mostly_true, 
                  pants_fire, context
    
    Labels (multi-class):
    - false, pants_fire → Fake (0)
    - barely_true, half_true → Borderline (mixed)
    - mostly_true → Real (1)
    """
    if not csv_path.exists():
        print(f"⚠️  LIAR dataset not found at {csv_path}")
        return None
    
    try:
        df = pd.read_csv(csv_path, sep="\t", header=None)
        # Manual column assignment for LIAR
        columns = [
            "statement_id", "statement", "subject", "speaker", "speaker_job",
            "state", "party", "barely_true", "false", "half_true",
            "mostly_true", "pants_fire", "context"
        ]
        df.columns = columns[:len(df.columns)]
        
        # Convert multi-class labels to binary
        # false, pants_fire → 0 (Fake)
        # mostly_true → 1 (Real)
        # Exclude: barely_true, half_true (ambiguous)
        def liar_label_to_binary(row):
            false_count = row["false"] + row["pants_fire"]
            true_count = row["mostly_true"]
            
            if false_count > true_count:
                return 0  # Fake
            elif true_count > false_count:
                return 1  # Real
            else:
                return None  # Ambiguous - exclude
        
        df["label"] = df.apply(liar_label_to_binary, axis=1)
        df = df[df["label"].notna()].copy()
        
        # Create unified text column
        df["text"] = (df["statement"].fillna("") + " " + 
                     df["context"].fillna("")).str.strip()
        
        # Keep only needed columns
        df = df[["text", "label"]].copy()
        df["source"] = "LIAR"
        
        print(f"✅ Loaded LIAR dataset: {len(df)} samples")
        return df
    
    except Exception as e:
        print(f"❌ Error loading LIAR dataset: {e}")
        return None


def load_isot_dataset(csv_path: Path) -> pd.DataFrame | None:
    """
    Load ISOT dataset (Fake and Real News).
    
    Columns: title, text, subject, date
    Separate files for fake and real news.
    """
    if not csv_path.exists():
        print(f"⚠️  ISOT dataset not found at {csv_path}")
        return None
    
    try:
        # ISOT typically has separate fake_news.csv and real_news.csv
        dfs = []
        
        # Try loading individual files
        fake_news_path = csv_path.parent / "fake_news.csv" if csv_path.is_file() else csv_path / "fake_news.csv"
        real_news_path = csv_path.parent / "real_news.csv" if csv_path.is_file() else csv_path / "real_news.csv"
        
        if fake_news_path.exists():
            df_fake = pd.read_csv(fake_news_path, index_col=0)
            df_fake["label"] = 0  # Fake
            dfs.append(df_fake)
            print(f"  ✓ Loaded fake news: {len(df_fake)} samples")
        
        if real_news_path.exists():
            df_real = pd.read_csv(real_news_path, index_col=0)
            df_real["label"] = 1  # Real
            dfs.append(df_real)
            print(f"  ✓ Loaded real news: {len(df_real)} samples")
        
        if not dfs:
            print(f"⚠️  No ISOT CSV files found")
            return None
        
        df = pd.concat(dfs, ignore_index=True)
        
        # Standardize text column
        if "title" in df.columns and "text" in df.columns:
            df["text"] = (df["title"].fillna("") + " " + 
                         df["text"].fillna("")).str.strip()
        elif "title" in df.columns:
            df["text"] = df["title"].fillna("")
        elif "text" not in df.columns:
            print("❌ ISOT dataset missing title or text column")
            return None
        
        df = df[["text", "label"]].copy()
        df["source"] = "ISOT"
        
        print(f"✅ Loaded ISOT dataset: {len(df)} total samples")
        return df
    
    except Exception as e:
        print(f"❌ Error loading ISOT dataset: {e}")
        return None


def load_fakenewsnet_dataset(json_dir: Path) -> pd.DataFrame | None:
    """
    Load FakeNewsNet dataset.
    
    FakeNewsNet has JSON files organized by source and news_id.
    Structure: news_id/news_content.json
    
    JSON fields depend on source, but typically include:
    - title, text, label (fake, real, mixed)
    """
    if not json_dir.exists():
        print(f"⚠️  FakeNewsNet dataset not found at {json_dir}")
        return None
    
    try:
        import json
        
        dfs = []
        count = 0
        
        # Scan all subdirectories for JSON files
        for source_dir in json_dir.iterdir():
            if not source_dir.is_dir():
                continue
            
            for news_dir in source_dir.iterdir():
                if not news_dir.is_dir():
                    continue
                
                json_file = news_dir / "news_content.json"
                if not json_file.exists():
                    continue
                
                try:
                    with open(json_file, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    
                    # Extract text and label
                    text_parts = []
                    if "title" in data:
                        text_parts.append(str(data["title"]))
                    if "text" in data:
                        text_parts.append(str(data["text"]))
                    
                    text = " ".join(text_parts).strip()
                    
                    # Map label
                    label_str = data.get("label", "").lower()
                    if label_str in ["fake", "unreliable", "misinformation"]:
                        label = 0
                    elif label_str in ["real", "reliable", "legitimate", "true"]:
                        label = 1
                    else:
                        continue  # Skip ambiguous
                    
                    dfs.append({
                        "text": text,
                        "label": label,
                        "source": "FakeNewsNet"
                    })
                    count += 1
                
                except Exception as e:
                    continue
        
        if not dfs:
            print(f"⚠️  No valid JSON files found in {json_dir}")
            return None
        
        df = pd.DataFrame(dfs)
        print(f"✅ Loaded FakeNewsNet dataset: {len(df)} samples")
        return df
    
    except Exception as e:
        print(f"❌ Error loading FakeNewsNet dataset: {e}")
        return None


def clean_text(text: str) -> str:
    """Basic text cleaning."""
    if not isinstance(text, str):
        return ""
    
    # Remove extra whitespace
    text = " ".join(text.split())
    # Remove URLs
    text = text.replace("http://", "").replace("https://", "").replace("www.", "")
    return text


def merge_and_clean_datasets(
    dfs: list[pd.DataFrame],
    min_text_length: int = 10,
    max_text_length: int = 5000,
) -> pd.DataFrame:
    """
    Merge datasets, remove duplicates, and apply quality checks.
    
    Args:
        dfs: List of DataFrames to merge
        min_text_length: Minimum text length to keep
        max_text_length: Maximum text length to keep
    
    Returns:
        Cleaned and merged DataFrame
    """
    print("\n" + "="*80)
    print("MERGING AND CLEANING DATASETS")
    print("="*80)
    
    # Merge all DataFrames
    df = pd.concat(dfs, ignore_index=True)
    print(f"\n1. Initial merged dataset: {len(df)} samples")
    
    # Remove rows with missing text
    df = df.dropna(subset=["text"])
    df = df[df["text"].str.len() > 0]
    print(f"2. After removing missing text: {len(df)} samples")
    
    # Clean text
    df["text"] = df["text"].apply(clean_text)
    
    # Apply length constraints
    df = df[(df["text"].str.len() >= min_text_length) & 
            (df["text"].str.len() <= max_text_length)]
    print(f"3. After length filtering ({min_text_length}-{max_text_length} chars): {len(df)} samples")
    
    # Ensure labels are binary
    df = df[df["label"].isin([0, 1])]
    print(f"4. After label validation (binary only): {len(df)} samples")
    
    # Remove exact duplicates
    initial_count = len(df)
    df = df.drop_duplicates(subset=["text"], keep="first")
    removed_dupes = initial_count - len(df)
    print(f"5. After removing exact duplicates: {len(df)} samples ({removed_dupes} removed)")
    
    # Remove near-duplicates (similar texts)
    # Simple approach: use string length similarity + word count
    df = df.reset_index(drop=True)
    print(f"6. Before deduplication check...")
    
    # Optional: More aggressive duplicate removal
    # For now, skip to save time - can be added if needed
    
    # Shuffle
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    print(f"7. After shuffling: {len(df)} samples")
    
    return df


def analyze_distribution(df: pd.DataFrame) -> None:
    """Analyze and display class distribution."""
    print("\n" + "="*80)
    print("CLASS DISTRIBUTION ANALYSIS")
    print("="*80)
    
    total = len(df)
    fake_count = (df["label"] == 0).sum()
    real_count = (df["label"] == 1).sum()
    
    fake_pct = (fake_count / total) * 100
    real_pct = (real_count / total) * 100
    
    print(f"\nTotal samples: {total:,}")
    print(f"Fake news:    {fake_count:,} ({fake_pct:.1f}%)")
    print(f"Real news:    {real_count:,} ({real_pct:.1f}%)")
    
    # Balance ratio
    if fake_count > 0 and real_count > 0:
        balance_ratio = max(fake_count, real_count) / min(fake_count, real_count)
        print(f"\nBalance ratio (max/min): {balance_ratio:.2f}x")
        if balance_ratio > 2:
            print("⚠️  Dataset is imbalanced - consider resampling")
        elif balance_ratio > 1.2:
            print("✓ Slight imbalance - acceptable for most models")
        else:
            print("✓ Well balanced!")
    
    # Source distribution
    print(f"\nSamples by source:")
    for source in df["source"].unique():
        count = (df["source"] == source).sum()
        pct = (count / total) * 100
        print(f"  {source:15s}: {count:6,} ({pct:5.1f}%)")


def main():
    """Main data pipeline."""
    print("\n" + "="*80)
    print("FAKE NEWS DATASET MERGER - DATA ENGINEERING PIPELINE")
    print("="*80)
    
    # Ensure output directory exists
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load datasets
    dfs = []
    
    # Try loading each dataset
    liar_path = DATA_RAW_DIR / "liar_dataset" / "train.tsv"
    if liar_path.exists():
        df = load_liar_dataset(liar_path)
        if df is not None:
            dfs.append(df)
    else:
        print(f"⚠️  LIAR dataset not found at {liar_path}")
        print("   Download from: https://www.cs.ucsb.edu/~william/data/liar_dataset.zip")
    
    isot_path = DATA_RAW_DIR / "ISOT"
    if isot_path.exists():
        df = load_isot_dataset(isot_path)
        if df is not None:
            dfs.append(df)
    else:
        print(f"⚠️  ISOT dataset not found at {isot_path}")
        print("   Download from: https://www.kaggle.com/datasets/mrisdal/fake-news")
    
    fakenewsnet_path = DATA_RAW_DIR / "fakenewsnet"
    if fakenewsnet_path.exists():
        df = load_fakenewsnet_dataset(fakenewsnet_path)
        if df is not None:
            dfs.append(df)
    else:
        print(f"⚠️  FakeNewsNet dataset not found at {fakenewsnet_path}")
        print("   Download from: https://github.com/KaiDMML/FakeNewsNet")
    
    if not dfs:
        print("\n❌ No datasets found! Please download at least one dataset:")
        print("   1. LIAR: https://www.cs.ucsb.edu/~william/data/liar_dataset.zip")
        print("   2. ISOT: https://www.kaggle.com/datasets/mrisdal/fake-news")
        print("   3. FakeNewsNet: https://github.com/KaiDMML/FakeNewsNet")
        return
    
    print(f"\n✓ Loaded {len(dfs)} dataset(s)")
    
    # Merge and clean
    df_merged = merge_and_clean_datasets(dfs)
    
    # Analyze distribution
    analyze_distribution(df_merged)
    
    # Save merged dataset
    print(f"\n" + "="*80)
    print("SAVING OUTPUT")
    print("="*80)
    
    # Save CSV
    df_merged.to_csv(MERGED_OUTPUT, index=False)
    file_size_mb = MERGED_OUTPUT.stat().st_size / (1024 * 1024)
    print(f"\n✅ Saved merged dataset to: {MERGED_OUTPUT}")
    print(f"   File size: {file_size_mb:.1f} MB")
    
    # Save statistics
    stats = {
        "total_samples": len(df_merged),
        "fake_count": (df_merged["label"] == 0).sum(),
        "real_count": (df_merged["label"] == 1).sum(),
        "sources": df_merged["source"].unique().tolist(),
        "text_min_length": df_merged["text"].str.len().min(),
        "text_max_length": df_merged["text"].str.len().max(),
        "text_avg_length": df_merged["text"].str.len().mean(),
    }
    
    stats_path = DATA_PROCESSED_DIR / "merge_statistics.txt"
    with open(stats_path, "w") as f:
        f.write("FAKE NEWS DATASET MERGE STATISTICS\n")
        f.write("="*80 + "\n\n")
        for key, value in stats.items():
            f.write(f"{key}: {value}\n")
    
    print(f"✅ Saved statistics to: {stats_path}")
    
    print(f"\n" + "="*80)
    print("PIPELINE COMPLETE!")
    print("="*80)
    print(f"\n📊 Dataset ready for training:")
    print(f"   Output CSV: {MERGED_OUTPUT}")
    print(f"   Total samples: {len(df_merged):,}")
    print(f"   Fake/Real ratio: {stats['fake_count']}/{stats['real_count']}")


if __name__ == "__main__":
    main()
