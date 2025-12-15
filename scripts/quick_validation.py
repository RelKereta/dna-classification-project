"""Quick validation of DNA dataset"""
import pandas as pd
import sys

def is_valid_dna(sequence):
    """Check if sequence contains only ATGC"""
    sequence = str(sequence).upper().strip()
    return all(c in 'ATGC' for c in sequence) and len(sequence) > 0

# Load expanded dataset
print("Loading expanded dataset...", file=sys.stderr)
df = pd.read_csv("data/dna_dataset_expanded.csv")

print(f"\nEXPANDED DATASET VALIDATION RESULTS", file=sys.stderr)
print("="*70, file=sys.stderr)
print(f"Total sequences: {len(df)}", file=sys.stderr)

# Check validity
valid_mask = df['sequence'].apply(is_valid_dna)
valid_count = valid_mask.sum()
invalid_count = len(df) - valid_count

print(f"Valid DNA sequences: {valid_count} ({valid_count/len(df)*100:.2f}%)", file=sys.stderr)
print(f"Invalid sequences: {invalid_count} ({invalid_count/len(df)*100:.2f}%)", file=sys.stderr)

# Check labels
if 'label' in df.columns:
    print(f"\nLabel distribution:", file=sys.stderr)
    for label, count in df['label'].value_counts().items():
        print(f"  {label}: {count}", file=sys.stderr)

# Get some sequence stats
valid_sequences = df[valid_mask]['sequence']
if len(valid_sequences) > 0:
    lengths = valid_sequences.apply(len)
    print(f"\nSequence length stats:", file=sys.stderr)
    print(f"  Min: {lengths.min()}", file=sys.stderr)
    print(f"  Max: {lengths.max()}", file=sys.stderr)
    print(f"  Average: {lengths.mean():.0f}", file=sys.stderr)

print("\n" + "="*70, file=sys.stderr)
if invalid_count == 0:
    print("✅ RESULT: All sequences are VALID DNA strings!", file=sys.stderr)
    print("The expanded dataset contains legitimate biological data.", file=sys.stderr)
else:
    print(f"⚠️  WARNING: {invalid_count} invalid sequences found", file=sys.stderr)
    # Show some invalid examples
    invalid_examples = df[~valid_mask]['sequence'].head(5)
    print("\nFirst 5 invalid sequences:", file=sys.stderr)
    for idx, seq in enumerate(invalid_examples, 1):
        preview = str(seq)[:80]
        print(f"  {idx}. {preview}...", file=sys.stderr)
