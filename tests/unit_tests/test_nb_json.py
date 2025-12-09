import sys
sys.path.append('src')
import pickle
import numpy as np
import json
from src.preprocessing import extract_kmers

# Load model
with open('models/naive_bayes_model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('models/naive_bayes_vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

# Test sequences
test_sequences = {
    'Plant': 'TGGATAAATGGGGTGCTTTCCGATCTACGGTCCCTCGGAACAAAGGGTTAGGCAGGTAGTATGGGCCCTCTGACTTCCAGCTATGTGCTTGTGCGGCTCC',
    'Mammal': 'ATCCTTTGGAGCCAAAGACTCGAACAGACATGCGAGACCTCTACCAACTGAAGGTTTCGTGAGCGCACTCCTTTGCCAAGATCTTGGTGAATAGTCTTTC',
    'Bacteria': 'ATGGCCGTTAAAGCCTCCGGGCGTTTTGTCCCTCCGTCAGCATTTACCGCAGGCACCGGTAAGACGTTTACCGGTGCTTATGCATGGAACGCGCCACGCG'
}

classes = ['Bacteria', 'Bird', 'Fish', 'Insect', 'Mammal', 'Plant']

results = {}

for name, seq in test_sequences.items():
    # Extract kmers with k=6
    kmers = extract_kmers([seq], k=6)
    X = vectorizer.transform(kmers)
    
    # Predict
    proba = model.predict_proba(X)[0]
    pred_class = classes[np.argmax(proba)]
    
    results[name] = {
        'expected': name,
        'predicted': pred_class,
        'confidence': float(np.max(proba) * 100),
        'correct': pred_class == name,
        'probabilities': {c: float(p * 100) for c, p in zip(classes, proba)}
    }

# Write to JSON
with open('naive_bayes_test_results.json', 'w') as f:
    json.dump(results, f, indent=2)

print("Results saved to naive_bayes_test_results.json")
