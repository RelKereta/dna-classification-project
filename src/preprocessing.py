"""
Data preprocessing utilities for DNA sequence classification.
Handles loading, cleaning, and feature extraction for all three models.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)


def load_and_clean_data(filepath='dna_dataset.csv', test_size=0.15, val_size=0.15):
    """
    Load DNA dataset and create stratified train/val/test splits.
    
    Args:
        filepath: Path to CSV file
        test_size: Proportion for test set (default 0.15)
        val_size: Proportion of remaining data for validation (default 0.15)
    
    Returns:
        Dictionary containing train/val/test splits for sequences and labels
    """
    print(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath)
    
    # Remove rows with missing sequences
    original_size = len(df)
    df = df.dropna(subset=['sequence'])
    print(f"Removed {original_size - len(df)} rows with missing sequences")
    
    # Verify only valid DNA characters (A, C, G, T)
    def is_valid_sequence(seq):
        return set(str(seq).upper()).issubset({'A', 'C', 'G', 'T'})
    
    df = df[df['sequence'].apply(is_valid_sequence)]
    print(f"Final dataset size: {len(df)} sequences")
    
    # Get sequences and labels
    sequences = df['sequence'].values
    labels = df['label'].values
    
    # Print class distribution
    print("\nClass distribution:")
    for label, count in pd.Series(labels).value_counts().items():
        print(f"  {label}: {count} ({count/len(labels)*100:.1f}%)")
    
    # Encode labels to integers
    label_encoder = LabelEncoder()
    labels_encoded = label_encoder.fit_transform(labels)
    
    # Create stratified train/test split
    X_temp, X_test, y_temp, y_test = train_test_split(
        sequences, labels_encoded, 
        test_size=test_size, 
        stratify=labels_encoded, 
        random_state=42
    )
    
    # Create stratified train/val split from remaining data
    val_size_adjusted = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, 
        test_size=val_size_adjusted, 
        stratify=y_temp, 
        random_state=42
    )
    
    print(f"\nData splits:")
    print(f"  Training: {len(X_train)} samples ({len(X_train)/len(df)*100:.1f}%)")
    print(f"  Validation: {len(X_val)} samples ({len(X_val)/len(df)*100:.1f}%)")
    print(f"  Test: {len(X_test)} samples ({len(X_test)/len(df)*100:.1f}%)")
    
    return {
        'X_train': X_train,
        'X_val': X_val,
        'X_test': X_test,
        'y_train': y_train,
        'y_val': y_val,
        'y_test': y_test,
        'label_encoder': label_encoder,
        'class_names': label_encoder.classes_
    }


def extract_kmers(sequences, k=4):
    """
    Extract k-mer features from DNA sequences.
    
    Args:
        sequences: Array of DNA sequences
        k: K-mer size (default 4)
    
    Returns:
        K-mer string representation of each sequence
    """
    kmer_sequences = []
    for seq in sequences:
        seq = str(seq).upper()
        kmers = [seq[i:i+k] for i in range(len(seq) - k + 1)]
        kmer_sequences.append(' '.join(kmers))
    return kmer_sequences


def create_kmer_features(X_train, X_val, X_test, k=4, max_features=5000):
    """
    Create k-mer count features using CountVectorizer.
    
    Args:
        X_train, X_val, X_test: Sequence arrays
        k: K-mer size
        max_features: Maximum number of k-mer features to keep
    
    Returns:
        Dictionary with vectorized features and the fitted vectorizer
    """
    print(f"\nExtracting {k}-mers...")
    
    # Convert sequences to k-mer strings
    train_kmers = extract_kmers(X_train, k)
    val_kmers = extract_kmers(X_val, k)
    test_kmers = extract_kmers(X_test, k)
    
    # Create count vectorizer
    vectorizer = CountVectorizer(max_features=max_features)
    
    # Fit on training data and transform all sets
    X_train_counts = vectorizer.fit_transform(train_kmers)
    X_val_counts = vectorizer.transform(val_kmers)
    X_test_counts = vectorizer.transform(test_kmers)
    
    print(f"Created feature matrix with {X_train_counts.shape[1]} k-mers")
    print(f"  Training shape: {X_train_counts.shape}")
    print(f"  Validation shape: {X_val_counts.shape}")
    print(f"  Test shape: {X_test_counts.shape}")
    
    return {
        'X_train': X_train_counts,
        'X_val': X_val_counts,
        'X_test': X_test_counts,
        'vectorizer': vectorizer,
        'k': k
    }


def one_hot_encode(sequences, max_length=1000):
    """
    One-hot encode DNA sequences for neural networks.
    
    Encoding: A=[1,0,0,0], C=[0,1,0,0], G=[0,0,1,0], T=[0,0,0,1]
    
    Args:
        sequences: Array of DNA sequences
        max_length: Fixed sequence length (pad/truncate to this)
    
    Returns:
        One-hot encoded array of shape (n_samples, max_length, 4)
    """
    n_samples = len(sequences)
    encoded = np.zeros((n_samples, max_length, 4), dtype=np.float32)
    
    # Mapping nucleotides to indices
    nucleotide_map = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
    
    for i, seq in enumerate(sequences):
        seq = str(seq).upper()
        # Truncate or use full sequence
        seq_len = min(len(seq), max_length)
        
        for j, nucleotide in enumerate(seq[:seq_len]):
            if nucleotide in nucleotide_map:
                encoded[i, j, nucleotide_map[nucleotide]] = 1.0
    
    return encoded


def prepare_cnn_data(X_train, X_val, X_test, y_train, y_val, y_test, 
                     max_length=1000, num_classes=6):
    """
    Prepare data for CNN models (one-hot encoding + categorical labels).
    
    Args:
        X_train, X_val, X_test: Sequence arrays
        y_train, y_val, y_test: Label arrays (integer encoded)
        max_length: Fixed sequence length
        num_classes: Number of classes for one-hot encoding labels
    
    Returns:
        Dictionary with one-hot encoded sequences and categorical labels
    """
    print("\nPreparing data for CNN...")
    print(f"One-hot encoding sequences (max length: {max_length}bp)...")
    
    X_train_encoded = one_hot_encode(X_train, max_length)
    X_val_encoded = one_hot_encode(X_val, max_length)
    X_test_encoded = one_hot_encode(X_test, max_length)
    
    print(f"  Training shape: {X_train_encoded.shape}")
    print(f"  Validation shape: {X_val_encoded.shape}")
    print(f"  Test shape: {X_test_encoded.shape}")
    
    # Convert labels to categorical (one-hot)
    from tensorflow.keras.utils import to_categorical
    y_train_cat = to_categorical(y_train, num_classes)
    y_val_cat = to_categorical(y_val, num_classes)
    y_test_cat = to_categorical(y_test, num_classes)
    
    return {
        'X_train': X_train_encoded,
        'X_val': X_val_encoded,
        'X_test': X_test_encoded,
        'y_train': y_train_cat,
        'y_val': y_val_cat,
        'y_test': y_test_cat,
        'y_train_int': y_train,
        'y_val_int': y_val,
        'y_test_int': y_test
    }


if __name__ == '__main__':
    # Test the preprocessing pipeline
    print("=" * 80)
    print("TESTING PREPROCESSING PIPELINE")
    print("=" * 80)
    
    # Load and split data
    data = load_and_clean_data('dna_dataset.csv')
    
    # Test k-mer extraction
    print("\n" + "=" * 80)
    print("TESTING K-MER EXTRACTION")
    print("=" * 80)
    kmer_data = create_kmer_features(
        data['X_train'], 
        data['X_val'], 
        data['X_test'], 
        k=4
    )
    
    # Test one-hot encoding
    print("\n" + "=" * 80)
    print("TESTING ONE-HOT ENCODING")
    print("=" * 80)
    cnn_data = prepare_cnn_data(
        data['X_train'], 
        data['X_val'], 
        data['X_test'],
        data['y_train'], 
        data['y_val'], 
        data['y_test']
    )
    
    print("\n" + "=" * 80)
    print("PREPROCESSING PIPELINE TEST COMPLETE")
    print("=" * 80)
