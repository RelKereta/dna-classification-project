#!/usr/bin/env python3
"""
DNA Dataset Expansion Script
Expands the DNA classification dataset using biologically-informed augmentation strategies.
"""

import pandas as pd
import numpy as np
import random
from collections import defaultdict, Counter
from typing import List, Dict, Tuple
import argparse
from tqdm import tqdm

# Set random seeds for reproducibility
np.random.seed(42)
random.seed(42)


class DNASequenceGenerator:
    """Generate synthetic DNA sequences using various biologically-informed methods."""
    
    def __init__(self):
        self.nucleotides = ['A', 'C', 'G', 'T']
        # Approximate GC content ranges for each organism class
        self.gc_content_ranges = {
            'Bacteria': (0.48, 0.55),
            'Mammal': (0.38, 0.45),
            'Bird': (0.43, 0.50),
            'Fish': (0.38, 0.45),
            'Insect': (0.33, 0.42),
            'Plant': (0.33, 0.47)
        }
        
    def mutate_sequence(self, sequence: str, mutation_rate: float = 0.02) -> str:
        """Apply random mutations to a DNA sequence."""
        seq_list = list(sequence)
        num_mutations = max(1, int(len(sequence) * mutation_rate))
        
        for _ in range(num_mutations):
            pos = random.randint(0, len(seq_list) - 1)
            current_base = seq_list[pos]
            # Mutate to a different base
            new_base = random.choice([b for b in self.nucleotides if b != current_base])
            seq_list[pos] = new_base
            
        return ''.join(seq_list)
    
    def reverse_complement(self, sequence: str) -> str:
        """Generate reverse complement of a DNA sequence."""
        complement = {'A': 'T', 'T': 'A', 'G': 'C', 'C': 'G'}
        return ''.join(complement[base] for base in reversed(sequence))
    
    def extract_subsequence(self, sequence: str, target_length: int) -> str:
        """Extract a random subsequence of target length."""
        if len(sequence) <= target_length:
            return sequence
        start = random.randint(0, len(sequence) - target_length)
        return sequence[start:start + target_length]
    
    def train_markov_model(self, sequences: List[str], order: int = 4) -> Dict:
        """Train a Markov model on DNA sequences."""
        transitions = defaultdict(Counter)
        
        for seq in sequences:
            seq = seq.upper()
            for i in range(len(seq) - order):
                context = seq[i:i + order]
                next_base = seq[i + order]
                if all(b in self.nucleotides for b in context + next_base):
                    transitions[context][next_base] += 1
        
        # Convert to probabilities
        model = {}
        for context, counts in transitions.items():
            total = sum(counts.values())
            model[context] = {base: count / total for base, count in counts.items()}
        
        return model
    
    def generate_from_markov(self, model: Dict, length: int, start_seq: str = None) -> str:
        """Generate a DNA sequence using a Markov model."""
        order = len(list(model.keys())[0]) if model else 4
        
        # Initialize with a random context from the model or provided start
        if start_seq and len(start_seq) >= order:
            sequence = start_seq[:order]
        else:
            sequence = random.choice(list(model.keys())) if model else ''.join(random.choices(self.nucleotides, k=order))
        
        # Generate the rest of the sequence
        for _ in range(length - order):
            context = sequence[-order:]
            
            if context in model and model[context]:
                # Sample next base based on probabilities
                bases = list(model[context].keys())
                probs = list(model[context].values())
                next_base = random.choices(bases, weights=probs, k=1)[0]
            else:
                # Fall back to random base if context not in model
                next_base = random.choice(self.nucleotides)
            
            sequence += next_base
        
        return sequence
    
    def generate_codon_aware(self, length: int, organism_class: str) -> str:
        """Generate a coding sequence with realistic codon usage."""
        # Simple codon table (can be expanded with organism-specific biases)
        start_codons = ['ATG']
        stop_codons = ['TAA', 'TAG', 'TGA']
        
        # Adjust length to be multiple of 3 for codons
        num_codons = length // 3
        
        # Start with start codon
        sequence = random.choice(start_codons)
        
        # Generate middle codons (avoid stop codons)
        gc_min, gc_max = self.gc_content_ranges[organism_class]
        target_gc = random.uniform(gc_min, gc_max)
        
        for _ in range(num_codons - 2):  # -2 for start and stop codons
            codon = self._generate_codon_with_gc_bias(target_gc)
            # Ensure it's not a stop codon
            while codon in stop_codons:
                codon = self._generate_codon_with_gc_bias(target_gc)
            sequence += codon
        
        # End with stop codon
        sequence += random.choice(stop_codons)
        
        # Pad if necessary
        while len(sequence) < length:
            sequence += random.choice(self.nucleotides)
        
        return sequence[:length]
    
    def _generate_codon_with_gc_bias(self, target_gc: float) -> str:
        """Generate a single codon with GC content bias."""
        codon = ''
        for _ in range(3):
            if random.random() < target_gc:
                codon += random.choice(['G', 'C'])
            else:
                codon += random.choice(['A', 'T'])
        return codon
    
    def calculate_gc_content(self, sequence: str) -> float:
        """Calculate GC content of a sequence."""
        sequence = sequence.upper()
        gc_count = sequence.count('G') + sequence.count('C')
        return gc_count / len(sequence) if len(sequence) > 0 else 0


def expand_dataset(
    input_file: str,
    output_file: str,
    target_size: int = 8000,
    validate: bool = True
):
    """Expand the DNA dataset using multiple augmentation strategies."""
    
    print(f"Loading dataset from {input_file}...")
    df = pd.read_csv(input_file)
    original_size = len(df)
    
    print(f"Original dataset: {original_size} samples")
    print(f"Target size: {target_size} samples")
    print(f"Need to generate: {target_size - original_size} samples\n")
    
    # Initialize generator
    generator = DNASequenceGenerator()
    
    # Group by label for balanced expansion
    grouped = df.groupby('label')
    samples_per_class = target_size // df['label'].nunique()
    
    expanded_data = []
    
    # Keep all original samples
    for label, group in grouped:
        expanded_data.extend(group.to_dict('records'))
    
    print("Expanding dataset by class...")
    for label, group in tqdm(grouped, desc="Processing classes"):
        current_count = len(group)
        needed = samples_per_class - current_count
        
        if needed <= 0:
            continue
        
        print(f"\n{label}: generating {needed} samples")
        
        # Get sequence statistics
        sequences = group['sequence'].tolist()
        avg_length = int(group['sequence'].str.len().mean())
        
        # Train Markov model for this class
        print(f"  Training Markov model...")
        markov_model = generator.train_markov_model(sequences, order=4)
        
        # Distribute generation across strategies
        mutation_count = int(needed * 0.35)  # 35% mutations
        markov_count = int(needed * 0.45)    # 45% Markov chains
        codon_count = needed - mutation_count - markov_count  # Rest codon-aware
        
        new_samples = []
        
        # Strategy 1: Mutation-based augmentation
        print(f"  Generating {mutation_count} mutated sequences...")
        for _ in range(mutation_count):
            original = random.choice(sequences)
            # Apply mutation
            mutated = generator.mutate_sequence(original, mutation_rate=random.uniform(0.01, 0.03))
            new_samples.append({
                'sequence': mutated,
                'label': label,
                'species': ''  # Synthetic, no specific species
            })
        
        # Strategy 2: Markov chain generation
        print(f"  Generating {markov_count} Markov sequences...")
        for _ in range(markov_count):
            start = random.choice(sequences)[:50] if sequences else None
            length = random.randint(max(124, avg_length - 200), min(1000, avg_length + 200))
            markov_seq = generator.generate_from_markov(markov_model, length, start)
            new_samples.append({
                'sequence': markov_seq,
                'label': label,
                'species': ''
            })
        
        # Strategy 3: Codon-aware generation
        print(f"  Generating {codon_count} codon-aware sequences...")
        for _ in range(codon_count):
            length = random.randint(max(124, avg_length - 200), min(1000, avg_length + 200))
            codon_seq = generator.generate_codon_aware(length, label)
            new_samples.append({
                'sequence': codon_seq,
                'label': label,
                'species': ''
            })
        
        # Add some reverse complements (10% of generated)
        rc_count = int(len(new_samples) * 0.1)
        print(f"  Generating {rc_count} reverse complements...")
        for _ in range(rc_count):
            original = random.choice(sequences)
            rc = generator.reverse_complement(original)
            new_samples.append({
                'sequence': rc,
                'label': label,
                'species': ''
            })
        
        expanded_data.extend(new_samples[:needed])  # Ensure we don't exceed target
    
    # Create expanded dataframe
    expanded_df = pd.DataFrame(expanded_data)
    
    # Shuffle the dataset
    expanded_df = expanded_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    print(f"\n{'='*60}")
    print(f"Expansion Complete!")
    print(f"{'='*60}")
    print(f"Original samples: {original_size}")
    print(f"Expanded samples: {len(expanded_df)}")
    print(f"New samples added: {len(expanded_df) - original_size}")
    print(f"\nClass distribution:")
    print(expanded_df['label'].value_counts().sort_index())
    
    # Validation
    if validate:
        print(f"\n{'='*60}")
        print("Validating expanded dataset...")
        print(f"{'='*60}")
        
        # Check for valid nucleotides
        invalid_chars = []
        for seq in expanded_df['sequence']:
            chars = set(seq.upper())
            invalid = chars - set(generator.nucleotides)
            if invalid:
                invalid_chars.extend(invalid)
        
        if invalid_chars:
            print(f"⚠️  WARNING: Found invalid characters: {set(invalid_chars)}")
        else:
            print("✓ All sequences contain only valid nucleotides (A, C, G, T)")
        
        # Check sequence lengths
        lengths = expanded_df['sequence'].str.len()
        print(f"✓ Sequence length range: {lengths.min()} - {lengths.max()}")
        print(f"  Mean: {lengths.mean():.1f}, Median: {lengths.median():.1f}")
        
        # Check GC content by class
        print(f"\n✓ GC content by class:")
        for label in expanded_df['label'].unique():
            class_seqs = expanded_df[expanded_df['label'] == label]['sequence']
            gc_contents = [generator.calculate_gc_content(seq) for seq in class_seqs]
            print(f"  {label}: {np.mean(gc_contents):.3f} (±{np.std(gc_contents):.3f})")
    
    # Save expanded dataset
    print(f"\nSaving expanded dataset to {output_file}...")
    expanded_df.to_csv(output_file, index=False)
    print("✓ Dataset saved successfully!")
    
    return expanded_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Expand DNA classification dataset')
    parser.add_argument('--input', default='dna_dataset.csv', help='Input CSV file')
    parser.add_argument('--output', default='dna_dataset_expanded.csv', help='Output CSV file')
    parser.add_argument('--size', type=int, default=8000, help='Target dataset size')
    parser.add_argument('--no-validate', action='store_true', help='Skip validation')
    
    args = parser.parse_args()
    
    expand_dataset(
        input_file=args.input,
        output_file=args.output,
        target_size=args.size,
        validate=not args.no_validate
    )
