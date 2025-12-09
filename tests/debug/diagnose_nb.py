"""
Diagnose Naive Bayes model to understand why it's giving uniform predictions
"""
import sys
sys.path.append('src')

import numpy as np
import pickle
from src.preprocessing import extract_kmers

print("=" * 80)
print("DIAGNOSING NAIVE BAYES MODEL")
print("=" * 80)

# Load model and vectorizer
print("\n1. Loading model and vectorizer...")
with open('models/naive_bayes_model.pkl', 'rb') as f:
    nb_model = pickle.load(f)
with open('models/naive_bayes_vectorizer.pkl', 'rb') as f:
    nb_vectorizer = pickle.load(f)

print(f"   Model type: {type(nb_model)}")
print(f"   Vectorizer type: {type(nb_vectorizer)}")

# Check model parameters
print("\n2. Model Parameters:")
print(f"   Alpha (smoothing): {nb_model.alpha}")
print(f"   Number of classes: {len(nb_model.classes_)}")
print(f"   Classes: {nb_model.classes_}")

# Check feature counts
print(f"\n3. Feature Information:")
print(f"   Number of features: {len(nb_vectorizer.get_feature_names_out())}")
print(f"   First 10 k-mers: {list(nb_vectorizer.get_feature_names_out()[:10])}")
print(f"   Max features setting: {nb_vectorizer.max_features}")

# Check class log priors
print(f"\n4. Class Log Priors (should vary if classes are balanced):")
for i, cls in enumerate(nb_model.classes_):
    print(f"   Class {cls}: {nb_model.class_log_prior_[i]:.6f}")

# Check feature log probabilities shape
print(f"\n5. Feature Log Probabilities:")
print(f"   Shape: {nb_model.feature_log_prob_.shape}")
print(f"   (classes x features)")

# Check if all feature probabilities are the same
print(f"\n6. Checking if feature probabilities vary:")
for i, cls in enumerate(nb_model.classes_):
    unique_vals = len(np.unique(np.round(nb_model.feature_log_prob_[i], 6)))
    print(f"   Class {cls}: {unique_vals} unique feature probability values")
    if unique_vals < 10:
        print(f"      WARNING: Very few unique values - model may not have learned!")

# Test with a sample sequence
print(f"\n7. Testing with Plant preset sequence:")
plant_seq = 'TGGATAAATGGGGTGCTTTCCGATCTACGGTCCCTCGGAACAAAGGGTTAGGCAGGTAGTATGGGCCCTCTGACTTCCAGCTATGTGCTTGTGCGGCTCC'
kmers = extract_kmers([plant_seq], k=4)
print(f"   Sequence length: {len(plant_seq)} bp")
print(f"   K-mer string (first 100 chars): {kmers[0][:100]}...")

X = nb_vectorizer.transform(kmers)
print(f"   Feature vector shape: {X.shape}")
print(f"   Non-zero features: {X.nnz}")
print(f"   Feature density: {X.nnz / X.shape[1]:.4f}")

# Get prediction
pred_proba = nb_model.predict_proba(X)[0]
print(f"\n8. Predictions:")
class_names = ['Bacteria', 'Bird', 'Fish', 'Insect', 'Mammal', 'Plant']
for i, (cls, prob) in enumerate(zip(class_names, pred_proba)):
    print(f"   {cls}: {prob*100:.2f}%")

# Check if predictions are uniform
std_dev = np.std(pred_proba)
print(f"\n9. Prediction Statistics:")
print(f"   Mean: {np.mean(pred_proba):.4f}")
print(f"   Std Dev: {std_dev:.6f}")
if std_dev < 0.001:
    print("   ⚠️  WARNING: Predictions are essentially uniform!")
    print("   This suggests the model has not learned meaningful patterns.")
else:
    print("   ✓ Predictions show variation")

print("\n" + "=" * 80)
