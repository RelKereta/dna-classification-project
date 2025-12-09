import pickle

# Load the vectorizer
with open('models/naive_bayes_vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

# Check some features
features = vectorizer.get_feature_names_out()
print(f"Total features: {len(features)}")
print(f"\nFirst 20 features:")
for i, feat in enumerate(features[:20]):
    print(f"  {i+1}. {feat} (length: {len(feat)})")

# Determine k-mer size from feature names
kmer_lengths = [len(feat) for feat in features]
print(f"\nK-mer size (determined from feature names): {max(set(kmer_lengths), key=kmer_lengths.count)}")
