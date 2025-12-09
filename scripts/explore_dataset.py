import pandas as pd
import json

# Load dataset
df = pd.read_csv('dna_dataset.csv')

# Create analysis dictionary
analysis = {}

# Basic info
analysis['shape'] = {'rows': df.shape[0], 'columns': df.shape[1]}
analysis['columns'] = list(df.columns)

# Label distribution
analysis['labels'] = {
    'unique': df['label'].unique().tolist(),
    'counts': df['label'].value_counts().to_dict(),
    'percentages': (df['label'].value_counts(normalize=True) * 100).to_dict()
}

# Species info
analysis['species'] = {
    'unique_count': int(df['species'].nunique()),
    'top_10': df['species'].value_counts().head(10).to_dict()
}

# Sequence lengths
df['seq_length'] = df['sequence'].apply(lambda x: len(str(x)) if pd.notna(x) else 0)
analysis['sequence_lengths'] = {
    'min': int(df['seq_length'].min()),
    'max': int(df['seq_length'].max()),
    'mean': float(df['seq_length'].mean()),
    'median': float(df['seq_length'].median()),
    'std': float(df['seq_length'].std())
}

# Characters in sequences
all_chars = set()
for seq in df['sequence'].dropna().head(100):
    all_chars.update(set(str(seq)))
analysis['characters_found'] = sorted(all_chars)

# Sample sequences
analysis['samples'] = {}
for label in df['label'].unique():
    sample = df[df['label'] == label].iloc[0]
    analysis['samples'][label] = {
        'species': sample['species'],
        'sequence_preview': str(sample['sequence'])[:100],
        'length': len(str(sample['sequence']))
    }

# Save to JSON
with open('dataset_info.json', 'w') as f:
    json.dump(analysis, f, indent=2)

print("Analysis saved to dataset_info.json")
print(f"Total samples: {analysis['shape']['rows']}")
print(f"Labels: {analysis['labels']['unique']}")
print(f"Label distribution: {analysis['labels']['counts']}")
