"""
Quick example script demonstrating how to use the GUI programmatically
or test sequences without the interface.
"""

import sys
sys.path.append('src')

from src.preprocessing import one_hot_encode, extract_kmers
import numpy as np
import pickle

# Example: Load models and make a prediction
def predict_dna_sequence(sequence, verbose=True):
    """
    Predict taxonomic group for a DNA sequence using trained models.
    
    Args:
        sequence: DNA sequence string (A, C, G, T)
        verbose: Print results
    
    Returns:
        Dictionary with predictions from each model
    """
    # Validate
    sequence = sequence.upper().replace(' ', '').replace('\n', '')
    if not all(c in 'ACGT' for c in sequence):
        raise ValueError("Invalid characters in sequence")
    
    class_names = ['Bacteria', 'Bird', 'Fish', 'Insect', 'Mammal', 'Plant']
    results = {}
    
    # Load and predict with Naive Bayes
    try:
        with open('models/naive_bayes_model.pkl', 'rb') as f:
            nb_model = pickle.load(f)
        with open('models/naive_bayes_vectorizer.pkl', 'rb') as f:
            nb_vectorizer = pickle.load(f)
        
        kmers = extract_kmers([sequence], k=6)  # Must match training k value
        X = nb_vectorizer.transform(kmers)
        proba = nb_model.predict_proba(X)[0]
        
        results['Naive Bayes'] = {
            'prediction': class_names[np.argmax(proba)],
            'confidence': float(np.max(proba)),
            'probabilities': {class_names[i]: float(proba[i]) for i in range(len(class_names))}
        }
    except Exception as e:
        if verbose:
            print(f"Naive Bayes: {e}")
    
    # Load and predict with CNN
    try:
        from tensorflow import keras
        cnn_model = keras.models.load_model('models/cnn_model.h5')
        
        X = one_hot_encode([sequence], max_length=1000)
        proba = cnn_model.predict(X, verbose=0)[0]
        
        results['CNN'] = {
            'prediction': class_names[np.argmax(proba)],
            'confidence': float(np.max(proba)),
            'probabilities': {class_names[i]: float(proba[i]) for i in range(len(class_names))}
        }
    except Exception as e:
        if verbose:
            print(f"CNN: {e}")
    
    # Load and predict with CNN-BiLSTM
    try:
        from tensorflow import keras
        bilstm_model = keras.models.load_model('models/cnn_bilstm_model.h5')
        
        X = one_hot_encode([sequence], max_length=1000)
        proba = bilstm_model.predict(X, verbose=0)[0]
        
        results['CNN-BiLSTM'] = {
            'prediction': class_names[np.argmax(proba)],
            'confidence': float(np.max(proba)),
            'probabilities': {class_names[i]: float(proba[i]) for i in range(len(class_names))}
        }
    except Exception as e:
        if verbose:
            print(f"CNN-BiLSTM: {e}")
    
    # Print results
    if verbose:
        print("\n" + "="*60)
        print(f"SEQUENCE: {sequence[:100]}{'...' if len(sequence) > 100 else ''}")
        print(f"LENGTH: {len(sequence)} bp")
        print("="*60)
        
        for model_name, result in results.items():
            print(f"\n{model_name}:")
            print(f"  Prediction: {result['prediction']}")
            print(f"  Confidence: {result['confidence']*100:.1f}%")
            print(f"  All probabilities:")
            for class_name, prob in sorted(result['probabilities'].items(), 
                                          key=lambda x: x[1], reverse=True):
                print(f"    {class_name:12s}: {prob*100:5.1f}%")
    
    return results


if __name__ == '__main__':
    # Example sequences
    examples = {
        'Mammal': 'ATCCTTTGGAGCCAAAGACTCGAACAGACATGCGAGACCTCTACCAACTGAAGGTTTCGTGAGCGCACTCCTTTGCCAAGATCTTGGTGAATAGTCTTTC',
        'Bacteria': 'ATGGCCGTTAAAGCCTCCGGGCGTTTTGTCCCTCCGTCAGCATTTACCGCAGGCACCGGTAAGACGTTTACCGGTGCTTATGCATGGAACGCGCCACGCG',
        'Plant': 'TGGATAAATGGGGTGCTTTCCGATCTACGGTCCCTCGGAACAAAGGGTTAGGCAGGTAGTATGGGCCCTCTGACTTCCAGCTATGTGCTTGTGCGGCTCC'
    }
    
    print("DNA Sequence Classification - Command Line Example")
    print("="*60)
    
    for name, sequence in examples.items():
        print(f"\n\nTesting {name} example:")
        results = predict_dna_sequence(sequence)
        
        # Check if prediction matches expected
        all_match = all(r['prediction'] == name for r in results.values())
        print(f"\n{'✓' if all_match else '✗'} All models agree: {name if all_match else 'NO'}")
