"""
Training script for CNN-BiLSTM model.
Uses one-hot encoded DNA sequences for classification.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
import json
import sys
import os

# Set random seeds
np.random.seed(42)
tf.random.set_seed(42)

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.preprocessing import load_and_clean_data, prepare_cnn_data
from src.models import create_cnn_bilstm_model, compile_model, get_callbacks


def train_cnn_bilstm(epochs=50, batch_size=32, learning_rate=0.001):
    """
    Train CNN-BiLSTM hybrid model for DNA sequence classification.
    
    Args:
        epochs: Maximum number of training epochs
        batch_size: Batch size for training
        learning_rate: Learning rate for optimizer
    
    Returns:
        Dictionary with model, history, and evaluation results
    """
    print("=" * 80)
    print("TRAINING CNN-BiLSTM MODEL")
    print("=" * 80)
    
    # Load and split data
    data = load_and_clean_data('data/dna_dataset_expanded.csv')
    
    # Prepare data for CNN-BiLSTM (one-hot encoding)
    cnn_data = prepare_cnn_data(
        data['X_train'],
        data['X_val'],
        data['X_test'],
        data['y_train'],
        data['y_val'],
        data['y_test'],
        max_length=1000,
        num_classes=len(data['class_names'])
    )
    
    # Create model
    print(f"\n{'='*80}")
    print("CREATING CNN-BiLSTM MODEL")
    print(f"{'='*80}")
    
    model = create_cnn_bilstm_model(
        input_shape=(1000, 4),
        num_classes=len(data['class_names'])
    )
    model = compile_model(model, learning_rate=learning_rate)
    
    print("\nModel architecture:")
    model.summary()
    print(f"\nTotal parameters: {model.count_params():,}")
    
    # Set up callbacks
    os.makedirs('models', exist_ok=True)
    callbacks = get_callbacks('models/cnn_bilstm_model.h5', patience=10)
    
    # Train model
    print(f"\n{'='*80}")
    print("TRAINING")
    print(f"{'='*80}")
    print(f"Epochs: {epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Learning rate: {learning_rate}")
    print("\nNote: BiLSTM training may take longer than standard CNN...")
    
    history = model.fit(
        cnn_data['X_train'],
        cnn_data['y_train'],
        validation_data=(cnn_data['X_val'], cnn_data['y_val']),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1
    )
    
    # Evaluate on test set
    print(f"\n{'='*80}")
    print("EVALUATION ON TEST SET")
    print(f"{'='*80}")
    
    test_results = model.evaluate(
        cnn_data['X_test'],
        cnn_data['y_test'],
        batch_size=batch_size,
        verbose=1
    )
    
    test_loss = test_results[0]
    test_accuracy = test_results[1]
    # Precision and recall may not be available if metrics weren't compiled
    test_precision = test_results[2] if len(test_results) > 2 else 0.0
    test_recall = test_results[3] if len(test_results) > 3 else 0.0
    
    print(f"\nTest Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"Test Precision: {test_precision:.4f}")
    print(f"Test Recall: {test_recall:.4f}")
    
    # Get predictions
    y_pred_proba = model.predict(cnn_data['X_test'], batch_size=batch_size)
    y_pred = np.argmax(y_pred_proba, axis=1)
    
    # Save training history
    print(f"\n{'='*80}")
    print("SAVING RESULTS")
    print(f"{'='*80}")
    
    os.makedirs('results/metrics', exist_ok=True)
    
    history_dict = {
        'loss': [float(x) for x in history.history['loss']],
        'accuracy': [float(x) for x in history.history['accuracy']],
        'val_loss': [float(x) for x in history.history['val_loss']],
        'val_accuracy': [float(x) for x in history.history['val_accuracy']]
    }
    
    # Add precision/recall metrics if they exist
    if 'precision' in history.history:
        history_dict['precision'] = [float(x) for x in history.history['precision']]
    if 'recall' in history.history:
        history_dict['recall'] = [float(x) for x in history.history['recall']]
    if 'val_precision' in history.history:
        history_dict['val_precision'] = [float(x) for x in history.history['val_precision']]
    if 'val_recall' in history.history:
        history_dict['val_recall'] = [float(x) for x in history.history['val_recall']]
    
    with open('results/metrics/cnn_bilstm_history.json', 'w') as f:
        json.dump(history_dict, f, indent=2)
    print("Saved training history to: results/metrics/cnn_bilstm_history.json")
    
    # Save final results
    final_results = {
        'model': 'CNN-BiLSTM',
        'test_loss': float(test_loss),
        'test_accuracy': float(test_accuracy),
        'test_precision': float(test_precision),
        'test_recall': float(test_recall),
        'total_params': int(model.count_params()),
        'epochs_trained': len(history.history['loss']),
        'batch_size': batch_size,
        'learning_rate': learning_rate
    }
    
    with open('results/metrics/cnn_bilstm_results.json', 'w') as f:
        json.dump(final_results, f, indent=2)
    print("Saved final results to: results/metrics/cnn_bilstm_results.json")
    
    # Save model
    model.save('models/cnn_bilstm_model.h5')
    print("Saved model to: models/cnn_bilstm_model.h5")
    
    return {
        'model': model,
        'history': history,
        'y_true': cnn_data['y_test_int'],
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba,
        'class_names': data['class_names'],
        'results': final_results
    }


if __name__ == '__main__':
    results = train_cnn_bilstm()
    
    print("\n" + "=" * 80)
    print("TRAINING COMPLETE")
    print("=" * 80)
    print(f"Test Accuracy: {results['results']['test_accuracy']:.4f}")
    print(f"Test Precision: {results['results']['test_precision']:.4f}")
    print(f"Test Recall: {results['results']['test_recall']:.4f}")
