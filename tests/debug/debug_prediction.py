"""
Debug script to test Plant preset prediction
"""
import sys
sys.path.append('src')

import numpy as np
import pickle
from src.preprocessing import extract_kmers, one_hot_encode

# Plant preset sequence
plant_seq = 'TGGATAAATGGGGTGCTTTCCGATCTACGGTCCCTCGGAACAAAGGGTTAGGCAGGTAGTATGGGCCCTCTGACTTCCAGCTATGTGCTTGTGCGGCTCC'

print("Testing Plant Preset Sequence")
print("=" * 80)
print(f"Sequence: {plant_seq}")
print(f"Length: {len(plant_seq)} bp")
print()

# Load Naive Bayes model
print("Loading Naive Bayes model...")
with open('models/naive_bayes_model.pkl', 'rb') as f:
    nb_model = pickle.load(f)
with open('models/naive_bayes_vectorizer.pkl', 'rb') as f:
    nb_vectorizer = pickle.load(f)

class_names = ['Bacteria', 'Bird', 'Fish', 'Insect', 'Mammal', 'Plant']

# Test Naive Bayes prediction
print("\nNaive Bayes Prediction:")
k = 6  # Must match training k value
kmers = extract_kmers([plant_seq], k)
print(f"K-mers extracted: {kmers[0][:100]}...")  # First 100 chars
X = nb_vectorizer.transform(kmers)
print(f"Feature matrix shape: {X.shape}")
pred_proba = nb_model.predict_proba(X)[0]
print(f"Probabilities: {pred_proba}")
for i, (cls, prob) in enumerate(zip(class_names, pred_proba)):
    print(f"  {i}: {cls}: {prob*100:.1f}%")
print(f"Predicted: {class_names[np.argmax(pred_proba)]}")

# Test with CNN if available
try:
    from tensorflow import keras
    print("\n\nLoading CNN model...")
    cnn_model = keras.models.load_model('models/cnn_model.h5')
    
    print("CNN Prediction:")
    X_cnn = one_hot_encode([plant_seq], max_length=1000)
    print(f"One-hot encoded shape: {X_cnn.shape}")
    pred_proba_cnn = cnn_model.predict(X_cnn, verbose=0)[0]
    print(f"Probabilities: {pred_proba_cnn}")
    for i, (cls, prob) in enumerate(zip(class_names, pred_proba_cnn)):
        print(f"  {i}: {cls}: {prob*100:.1f}%")
    print(f"Predicted: {class_names[np.argmax(pred_proba_cnn)]}")
except Exception as e:
    print(f"CNN test failed: {e}")

print("\n" + "=" * 80)
