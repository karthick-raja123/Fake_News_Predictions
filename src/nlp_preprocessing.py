"""
NLP Preprocessing Pipeline for Fake News Detection

Comprehensive text preprocessing including:
- Lowercasing
- Punctuation removal
- Stopword removal
- Lemmatization
- Short word filtering

Production-ready with caching and batch processing.
"""

from __future__ import annotations

import re
import string
from pathlib import Path
from typing import Optional
import pickle
import warnings

import pandas as pd
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Suppress warnings
warnings.filterwarnings("ignore")

# Download required NLTK data (idempotent)
try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab", quiet=True)

try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords", quiet=True)

try:
    nltk.data.find("corpora/wordnet")
except LookupError:
    nltk.download("wordnet", quiet=True)

try:
    nltk.data.find("corpora/omw-1.4")
except LookupError:
    nltk.download("omw-1.4", quiet=True)


# ============================================================================
# PREPROCESSING CLASS
# ============================================================================

class TextPreprocessor:
    """
    Production-ready text preprocessing pipeline.
    
    Features:
    - Lowercase conversion
    - Punctuation removal
    - Stopword filtering (English)
    - Lemmatization (morphological)
    - Short word removal (< 3 chars by default)
    - Caching for performance
    """
    
    def __init__(
        self,
        min_word_length: int = 3,
        remove_stopwords: bool = True,
        lemmatize: bool = True,
        cache_size: int = 10000,
    ):
        """
        Initialize preprocessor.
        
        Args:
            min_word_length: Minimum characters in a word (default: 3)
            remove_stopwords: Whether to remove stopwords (default: True)
            lemmatize: Whether to apply lemmatization (default: True)
            cache_size: Number of results to cache (default: 10000)
        """
        self.min_word_length = min_word_length
        self.remove_stopwords = remove_stopwords
        self.lemmatize = lemmatize
        
        # Initialize NLTK components
        self.lemmatizer = WordNetLemmatizer()
        self.english_stopwords = set(stopwords.words("english"))
        
        # Cache for performance
        self.cache = {}
        self.cache_size = cache_size
    
    def preprocess(self, text: str) -> str:
        """
        Apply full preprocessing pipeline to text.
        
        Pipeline steps:
        1. Lowercase
        2. Remove URLs
        3. Remove HTML tags
        4. Remove punctuation
        5. Tokenize
        6. Remove stopwords (optional)
        7. Filter short words
        8. Lemmatize (optional)
        9. Join back to string
        
        Args:
            text: Input text to preprocess
            
        Returns:
            Cleaned and processed text
        """
        # Check cache first
        if text in self.cache:
            return self.cache[text]
        
        # Step 1: Lowercase
        text = text.lower()
        
        # Step 2: Remove URLs
        text = re.sub(r"http\S+|www.\S+", "", text)
        
        # Step 3: Remove HTML tags
        text = re.sub(r"<.*?>", "", text)
        
        # Step 4: Remove punctuation
        text = text.translate(str.maketrans("", "", string.punctuation))
        
        # Step 5: Tokenize
        tokens = word_tokenize(text)
        
        # Step 6: Remove stopwords
        if self.remove_stopwords:
            tokens = [
                token for token in tokens
                if token not in self.english_stopwords
            ]
        
        # Step 7: Remove short words
        tokens = [
            token for token in tokens
            if len(token) >= self.min_word_length
        ]
        
        # Step 8: Lemmatize
        if self.lemmatize:
            tokens = [self.lemmatizer.lemmatize(token) for token in tokens]
        
        # Step 9: Join back
        result = " ".join(tokens)
        
        # Cache result (simple LRU-like caching)
        if len(self.cache) < self.cache_size:
            self.cache[text] = result
        
        return result
    
    def preprocess_batch(
        self,
        texts: list[str] | pd.Series,
        show_progress: bool = True,
    ) -> list[str]:
        """
        Preprocess multiple texts efficiently.
        
        Args:
            texts: List or Series of texts
            show_progress: Show progress indicator
            
        Returns:
            List of preprocessed texts
        """
        if isinstance(texts, pd.Series):
            texts = texts.tolist()
        
        results = []
        total = len(texts)
        
        for idx, text in enumerate(texts):
            if show_progress and (idx + 1) % max(1, total // 10) == 0:
                pct = ((idx + 1) / total) * 100
                print(f"  Processing: {pct:.0f}%", end="\r")
            
            results.append(self.preprocess(text))
        
        if show_progress:
            print("  Processing: 100% ✓")
        
        return results
    
    def clear_cache(self) -> None:
        """Clear preprocessing cache."""
        self.cache.clear()
    
    def cache_stats(self) -> dict:
        """Get cache statistics."""
        return {
            "cached_items": len(self.cache),
            "max_size": self.cache_size,
            "usage_percent": (len(self.cache) / self.cache_size) * 100,
        }


# ============================================================================
# EXAMPLE TRANSFORMATIONS
# ============================================================================

def show_transformation_examples() -> None:
    """Display before/after examples of preprocessing."""
    examples = [
        "Scientists have discovered a MIRACLE cure for cancer hidden by pharmaceutical companies!!!",
        "Government is secretly tracking all citizens through 5G networks... unbelievable!",
        "Vaccines contain microchips designed to control human behavior. http://example.com",
        "The Earth is flat and NASA has been lying for decades. Visit www.flatearth.com",
        "New peer-reviewed study shows exercise improves cardiovascular health significantly.",
        "FDA approves new treatment after extensive safety trials and validation.",
        "Experts allegedly claim this will shock you - don't miss out!!!",
        "Research confirms link between sleep and cognitive function, says Dr. Smith.",
    ]
    
    preprocessor = TextPreprocessor(
        min_word_length=3,
        remove_stopwords=True,
        lemmatize=True,
    )
    
    print("\n" + "="*80)
    print("TEXT PREPROCESSING TRANSFORMATION EXAMPLES")
    print("="*80)
    
    for idx, example in enumerate(examples, 1):
        cleaned = preprocessor.preprocess(example)
        
        print(f"\n📝 Example {idx}:")
        print(f"  BEFORE: {example}")
        print(f"  AFTER:  {cleaned}")
        print(f"  Tokens: {len(cleaned.split())} words")
    
    print(f"\n\n📊 CACHE STATS:")
    stats = preprocessor.cache_stats()
    print(f"  Cached items: {stats['cached_items']}/{stats['max_size']}")
    print(f"  Usage: {stats['usage_percent']:.1f}%")


# ============================================================================
# DATASET PROCESSING
# ============================================================================

def process_dataset(
    input_path: Path | str,
    output_path: Path | str,
    text_column: str = "text",
    show_progress: bool = True,
) -> pd.DataFrame:
    """
    Apply preprocessing pipeline to entire dataset.
    
    Args:
        input_path: Path to input CSV
        output_path: Path to save preprocessed CSV
        text_column: Name of text column to preprocess
        show_progress: Show progress indicator
        
    Returns:
        Preprocessed DataFrame
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    
    # Load dataset
    print(f"\n{'='*80}")
    print("PROCESSING DATASET")
    print(f"{'='*80}")
    print(f"\n📂 Loading: {input_path}")
    
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    
    df = pd.read_csv(input_path, dtype={text_column: str})
    print(f"✓ Loaded {len(df)} records")
    
    # Initialize preprocessor
    preprocessor = TextPreprocessor(
        min_word_length=3,
        remove_stopwords=True,
        lemmatize=True,
        cache_size=len(df),
    )
    
    # Process texts
    print(f"\n🔄 Preprocessing {len(df)} texts...")
    df[f"{text_column}_cleaned"] = preprocessor.preprocess_batch(
        df[text_column],
        show_progress=show_progress,
    )
    
    # Statistics
    print(f"\n📊 PREPROCESSING STATISTICS:")
    print(f"\n  Original text lengths:")
    print(f"    Mean:  {df[text_column].str.len().mean():.0f} characters")
    print(f"    Min:   {df[text_column].str.len().min()} characters")
    print(f"    Max:   {df[text_column].str.len().max()} characters")
    
    print(f"\n  Preprocessed text lengths:")
    print(f"    Mean:  {df[f'{text_column}_cleaned'].str.len().mean():.0f} characters")
    print(f"    Median: {df[f'{text_column}_cleaned'].str.len().median():.0f} characters")
    
    print(f"\n  Word counts:")
    df["word_count"] = df[f"{text_column}_cleaned"].str.split().str.len()
    print(f"    Mean:  {df['word_count'].mean():.0f} words")
    print(f"    Min:   {df['word_count'].min()} words")
    print(f"    Max:   {df['word_count'].max()} words")
    
    # Class distribution
    if "label" in df.columns:
        print(f"\n  Class distribution:")
        for label_val in sorted(df["label"].unique()):
            count = (df["label"] == label_val).sum()
            pct = (count / len(df)) * 100
            label_name = "FAKE" if label_val == 0 else "REAL"
            print(f"    {label_name} (label={int(label_val)}): {count:6,} ({pct:5.1f}%)")
    
    # Save processed dataset
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\n✅ Saved preprocessed dataset: {output_path}")
    
    # Show sample records
    print(f"\n{'='*80}")
    print("SAMPLE RECORDS (PREPROCESSED)")
    print(f"{'='*80}")
    
    for idx in range(min(3, len(df))):
        row = df.iloc[idx]
        if "label" in df.columns:
            label_name = "FAKE" if row["label"] == 0 else "REAL"
            print(f"\n📰 Record {idx + 1} ({label_name}):")
        else:
            print(f"\n📰 Record {idx + 1}:")
        print(f"  Original:    {row[text_column][:100]}...")
        print(f"  Cleaned:     {row[f'{text_column}_cleaned'][:100]}...")
        print(f"  Words:       {row['word_count']}")
    
    return df


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def get_preprocessor(
    min_word_length: int = 3,
    remove_stopwords: bool = True,
    lemmatize: bool = True,
) -> TextPreprocessor:
    """
    Factory function to create preprocessor with custom settings.
    
    Args:
        min_word_length: Minimum word length
        remove_stopwords: Enable stopword removal
        lemmatize: Enable lemmatization
        
    Returns:
        Configured TextPreprocessor instance
    """
    return TextPreprocessor(
        min_word_length=min_word_length,
        remove_stopwords=remove_stopwords,
        lemmatize=lemmatize,
    )


def preprocess_single_text(
    text: str,
    min_word_length: int = 3,
    remove_stopwords: bool = True,
    lemmatize: bool = True,
) -> str:
    """
    Quick preprocessing for single text (no caching).
    
    Args:
        text: Input text
        min_word_length: Minimum word length
        remove_stopwords: Enable stopword removal
        lemmatize: Enable lemmatization
        
    Returns:
        Preprocessed text
    """
    preprocessor = TextPreprocessor(
        min_word_length=min_word_length,
        remove_stopwords=remove_stopwords,
        lemmatize=lemmatize,
    )
    return preprocessor.preprocess(text)


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    # Show transformation examples
    show_transformation_examples()
    
    # Process demo dataset
    print("\n\n" + "="*80)
    print("PROCESSING DEMO DATASET")
    print("="*80)
    
    demo_input = Path("data/processed/merged_fake_news_demo.csv")
    demo_output = Path("data/processed/merged_fake_news_demo_preprocessed.csv")
    
    if demo_input.exists():
        df_processed = process_dataset(
            input_path=demo_input,
            output_path=demo_output,
            text_column="text",
            show_progress=True,
        )
        
        print(f"\n✅ COMPLETE!")
        print(f"\nOutput file: {demo_output}")
        print(f"Total records processed: {len(df_processed)}")
    else:
        print(f"\n⚠️  Demo dataset not found: {demo_input}")
        print(f"   Run: python src/demo_merge_datasets.py")
