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

# Test sequences
test_sequences = {
    'Plant': 'TGGATAAATGGGGTGCTTTCCGATCTACGGTCCCTCGGAACAAAGGGTTAGGCAGGTAGTATGGGCCCTCTGACTTCCAGCTATGTGCTTGTGCGGCTCC',
    'Mammal': 'ATCCTTTGGAGCCAAAGACTCGAACAGACATGCGAGACCTCTACCAACTGAAGGTTTCGTGAGCGCACTCCTTTGCCAAGATCTTGGTGAATAGTCTTTC',
    'Bacteria': 'ATGGCCGTTAAAGCCTCCGGGCGTTTTGTCCCTCCGTCAGCATTTACCGCAGGCACCGGTAAGACGTTTACCGGTGCTTATGCATGGAACGCGCCACGCG'
}

classes = ['Bacteria', 'Bird', 'Fish', 'Insect', 'Mammal', 'Plant']

print("TESTING NAIVE BAYES WITH K=6")
print("=" * 60)

for name, seq in test_sequences.items():
    print(f"\nExpected: {name}")
    print(f"Sequence: {seq[:50]}...")
    
    # Extract kmers with k=6
    kmers = extract_kmers([seq], k=6)
    X = vectorizer.transform(kmers)
    
    # Predict
    proba = model.predict_proba(X)[0]
    pred_class = classes[np.argmax(proba)]
    
    print(f"Predicted: {pred_class} ({np.max(proba)*100:.1f}%)")
    print("All probabilities:")
    for c, p in zip(classes, proba):
        print(f"  {c:12s}: {p*100:5.1f}%")
    
    # Check if correct
    if pred_class == name:
        print("  CORRECT")
    else:
        print("  WRONG")

print("\n" + "=" * 60)
