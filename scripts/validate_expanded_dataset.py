"""
Validate DNA Dataset - Check if sequences are valid DNA strings
"""
import pandas as pd
import re
from collections import Counter

def is_valid_dna(sequence):
    """Check if sequence contains only valid DNA nucleotides (A, T, G, C)"""
    # Convert to uppercase and remove whitespace
    sequence = str(sequence).upper().strip()
    # Check if it's empty
    if not sequence:
        return False, "Empty sequence"
    # Check if it contains only ATGC
    valid_chars = set('ATGC')
    sequence_chars = set(sequence)
    if not sequence_chars.issubset(valid_chars):
        invalid_chars = sequence_chars - valid_chars
        return False, f"Invalid characters: {invalid_chars}"
    return True, "Valid"

def analyze_dataset(filepath):
    """Analyze the DNA dataset for validity"""
    print(f"Analyzing dataset: {filepath}")
    print("="*80)
    
    # Load dataset
    df = pd.read_csv(filepath)
    print(f"\nDataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    
    # Check for required columns
    if 'sequence' not in df.columns:
        print("ERROR: 'sequence' column not found!")
        return
    
    # Analyze sequences
    print("\n" + "="*80)
    print("SEQUENCE VALIDATION")
    print("="*80)
    
    valid_count = 0
    invalid_count = 0
    invalid_examples = []
    
    # Check sequence lengths
    sequence_lengths = []
    
    for idx, row in df.iterrows():
        sequence = row['sequence']
        is_valid, message = is_valid_dna(sequence)
        
        if is_valid:
            valid_count += 1
            sequence_lengths.append(len(str(sequence)))
        else:
            invalid_count += 1
            if len(invalid_examples) < 10:  # Store first 10 invalid examples
                invalid_examples.append({
                    'index': idx,
                    'sequence_preview': str(sequence)[:100],
                    'reason': message
                })
    
    print(f"\nTotal sequences: {len(df)}")
    print(f"Valid DNA sequences: {valid_count} ({valid_count/len(df)*100:.2f}%)")
    print(f"Invalid sequences: {invalid_count} ({invalid_count/len(df)*100:.2f}%)")
    
    if invalid_examples:
        print("\n" + "-"*80)
        print("INVALID SEQUENCE EXAMPLES:")
        print("-"*80)
        for example in invalid_examples:
            print(f"\nRow {example['index']}:")
            print(f"  Reason: {example['reason']}")
            print(f"  Preview: {example['sequence_preview']}...")
    
    if sequence_lengths:
        print("\n" + "="*80)
        print("SEQUENCE LENGTH STATISTICS")
        print("="*80)
        print(f"Min length: {min(sequence_lengths)}")
        print(f"Max length: {max(sequence_lengths)}")
        print(f"Average length: {sum(sequence_lengths)/len(sequence_lengths):.2f}")
        print(f"Median length: {sorted(sequence_lengths)[len(sequence_lengths)//2]}")
    
    # Analyze labels
    if 'label' in df.columns:
        print("\n" + "="*80)
        print("LABEL DISTRIBUTION")
        print("="*80)
        label_counts = df['label'].value_counts()
        for label, count in label_counts.items():
            print(f"{label}: {count} ({count/len(df)*100:.2f}%)")
    
    # Analyze species if column exists
    if 'species' in df.columns:
        print("\n" + "="*80)
        print("SPECIES DISTRIBUTION")
        print("="*80)
        # Count non-empty species
        species_data = df['species'].dropna()
        if len(species_data) > 0:
            species_counts = species_data.value_counts()
            print(f"\nTotal with species info: {len(species_data)}")
            print(f"\nTop 10 species:")
            for species, count in species_counts.head(10).items():
                print(f"  {species}: {count}")
        else:
            print("No species information available")
    
    # Nucleotide composition analysis for valid sequences
    if valid_count > 0:
        print("\n" + "="*80)
        print("NUCLEOTIDE COMPOSITION (Sample of 1000 sequences)")
        print("="*80)
        
        sample_size = min(1000, valid_count)
        sample_sequences = df[df['sequence'].apply(lambda x: is_valid_dna(x)[0])]['sequence'].sample(sample_size)
        
        total_nucleotides = Counter()
        for seq in sample_sequences:
            total_nucleotides.update(str(seq).upper())
        
        total_count = sum(total_nucleotides.values())
        print(f"\nTotal nucleotides analyzed: {total_count}")
        for nucleotide in ['A', 'T', 'G', 'C']:
            count = total_nucleotides.get(nucleotide, 0)
            percentage = (count / total_count * 100) if total_count > 0 else 0
            print(f"{nucleotide}: {count:,} ({percentage:.2f}%)")
    
    print("\n" + "="*80)
    print("CONCLUSION")
    print("="*80)
    
    if invalid_count == 0:
        print("✓ All sequences are VALID DNA strings containing only A, T, G, C")
        print("✓ The dataset appears to be legitimate biological data")
    elif invalid_count < len(df) * 0.01:  # Less than 1% invalid
        print("✓ Most sequences are valid DNA strings")
        print(f"! Warning: {invalid_count} sequences contain invalid characters or are malformed")
    else:
        print(f"✗ Significant number of invalid sequences detected ({invalid_count}/{len(df)})")
        print("✗ The dataset may contain random strings or corrupted data")

if __name__ == "__main__":
    # Analyze expanded dataset
    print("\n" + "="*80)
    print("EXPANDED DATASET ANALYSIS")
    print("="*80)
    analyze_dataset("c:/Users/ASUS/Downloads/Bijibiologi/data/dna_dataset_expanded.csv")
    
    print("\n\n" + "="*80)
    print("ORIGINAL DATASET ANALYSIS (For Comparison)")
    print("="*80)
    analyze_dataset("c:/Users/ASUS/Downloads/Bijibiologi/data/dna_dataset.csv")
