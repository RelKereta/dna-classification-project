import sys
sys.path.append('src')
import pickle
import numpy as np
from src.preprocessing import extract_kmers

# Load model
with open('models/naive_bayes_model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('models/naive_bayes_vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

# Test sequence
seq = 'TGGATAAATGGGGTGCTTTCCGATCTACGGTCCCTCGGAACAAAGGGTTAGGCAGGTAGTATGGGCCCTCTGACTTCCAGCTATGTGCTTGTGCGGCTCC'

# Extract kmers - THIS IS THE KEY
kmers = extract_kmers([seq], k=4)
print("K-mer string length:", len(kmers[0]))
print("First 50 chars:", kmers[0][:50])

# Transform
X = vectorizer.transform(kmers)
print("Feature shape:", X.shape)
print("Non-zero:", X.nnz)

# Predict
proba = model.predict_proba(X)[0]
print("\nProbabilities:")
classes = ['Bacteria', 'Bird', 'Fish', 'Insect', 'Mammal', 'Plant']
for c, p in zip(classes, proba):
    print(f"  {c}: {p:.4f}")

print("\nChecking model info:")
print(f"  Best k from results: 6")
print(f"  Extracting with k: 4")
print("\n⚠️  MISMATCH DETECTED!")
