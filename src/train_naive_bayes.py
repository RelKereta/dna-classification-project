"""
Training script for Multinomial Naive Bayes classifier.
Uses k-mer features for DNA sequence classification.
"""

import numpy as np
import pandas as pd
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import GridSearchCV
import pickle
import json
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.preprocessing import load_and_clean_data, create_kmer_features

# Set random seed
np.random.seed(42)


def train_naive_bayes(k_values=[3, 4, 5, 6], alpha_values=[0.1, 0.5, 1.0]):
    """
    Train Multinomial Naive Bayes with grid search over k-mer sizes and alpha.
    
    Args:
        k_values: List of k-mer sizes to try
        alpha_values: List of smoothing parameter values
    
    Returns:
        Dictionary with best model, vectorizer, and performance metrics
    """
    print("=" * 80)
    print("TRAINING MULTINOMIAL NAIVE BAYES CLASSIFIER")
    print("=" * 80)
    
    # Load and split data
    data = load_and_clean_data('data/dna_dataset_expanded.csv')
    
    best_accuracy = 0
    best_k = None
    best_model = None
    best_vectorizer = None
    best_alpha = None
    
    results = []
    
    # Grid search over k-mer sizes
    for k in k_values:
        print(f"\n{'='*80}")
        print(f"Testing k={k}")
        print(f"{'='*80}")
        
        # Create k-mer features
        kmer_data = create_kmer_features(
            data['X_train'], 
            data['X_val'], 
            data['X_test'],
            k=k,
            max_features=5000
        )
        
        # Grid search over alpha values
        for alpha in alpha_values:
            print(f"\nTraining with alpha={alpha}...")
            
            # Train model
            model = MultinomialNB(alpha=alpha)
            model.fit(kmer_data['X_train'], data['y_train'])
            
            # Evaluate on validation set
            val_accuracy = model.score(kmer_data['X_val'], data['y_val'])
            train_accuracy = model.score(kmer_data['X_train'], data['y_train'])
            
            print(f"  Training accuracy: {train_accuracy:.4f}")
            print(f"  Validation accuracy: {val_accuracy:.4f}")
            
            results.append({
                'k': k,
                'alpha': alpha,
                'train_accuracy': float(train_accuracy),
                'val_accuracy': float(val_accuracy)
            })
            
            # Track best model
            if val_accuracy > best_accuracy:
                best_accuracy = val_accuracy
                best_k = k
                best_alpha = alpha
                best_model = model
                best_vectorizer = kmer_data['vectorizer']
    
    print(f"\n{'='*80}")
    print(f"BEST MODEL SELECTION")
    print(f"{'='*80}")
    print(f"Best k-mer size: {best_k}")
    print(f"Best alpha: {best_alpha}")
    print(f"Best validation accuracy: {best_accuracy:.4f}")
    
    # Retrain on train+val with best parameters and evaluate on test
    print(f"\n{'='*80}")
    print(f"FINAL EVALUATION ON TEST SET")
    print(f"{'='*80}")
    
    # Create features for final training (train+val) and test
    X_train_val = np.concatenate([data['X_train'], data['X_val']])
    y_train_val = np.concatenate([data['y_train'], data['y_val']])
    
    final_kmer_data = create_kmer_features(
        X_train_val,
        data['X_test'],
        data['X_test'],  # Dummy, won't be used
        k=best_k,
        max_features=5000
    )
    
    # Train final model
    final_model = MultinomialNB(alpha=best_alpha)
    final_model.fit(final_kmer_data['X_train'], y_train_val)
    
    # Evaluate on test set
    test_accuracy = final_model.score(final_kmer_data['X_val'], data['y_test'])
    print(f"Test accuracy: {test_accuracy:.4f}")
    
    # Get predictions for evaluation
    y_pred = final_model.predict(final_kmer_data['X_val'])
    y_pred_proba = final_model.predict_proba(final_kmer_data['X_val'])
    
    # Save model and vectorizer
    print(f"\n{'='*80}")
    print(f"SAVING MODEL")
    print(f"{'='*80}")
    
    os.makedirs('models', exist_ok=True)
    
    with open('models/naive_bayes_model.pkl', 'wb') as f:
        pickle.dump(final_model, f)
    print("Saved model to: models/naive_bayes_model.pkl")
    
    with open('models/naive_bayes_vectorizer.pkl', 'wb') as f:
        pickle.dump(final_kmer_data['vectorizer'], f)
    print("Saved vectorizer to: models/naive_bayes_vectorizer.pkl")
    
    # Save grid search results
    os.makedirs('results/metrics', exist_ok=True)
    
    with open('results/metrics/naive_bayes_grid_search.json', 'w') as f:
        json.dump(results, f, indent=2)
    print("Saved grid search results to: results/metrics/naive_bayes_grid_search.json")
    
    # Save final results
    final_results = {
        'model': 'Multinomial Naive Bayes',
        'best_k': int(best_k),
        'best_alpha': float(best_alpha),
        'test_accuracy': float(test_accuracy),
        'num_features': int(final_kmer_data['X_train'].shape[1])
    }
    
    with open('results/metrics/naive_bayes_results.json', 'w') as f:
        json.dump(final_results, f, indent=2)
    print("Saved final results to: results/metrics/naive_bayes_results.json")
    
    return {
        'model': final_model,
        'vectorizer': final_kmer_data['vectorizer'],
        'y_true': data['y_test'],
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba,
        'class_names': data['class_names'],
        'results': final_results
    }


if __name__ == '__main__':
    results = train_naive_bayes()
    
    print("\n" + "=" * 80)
    print("TRAINING COMPLETE")
    print("=" * 80)
    print(f"Test Accuracy: {results['results']['test_accuracy']:.4f}")
    print(f"Best k-mer size: {results['results']['best_k']}")
    print(f"Best alpha: {results['results']['best_alpha']}")
