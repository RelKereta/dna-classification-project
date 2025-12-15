
"""
Master script to train all three models sequentially.
Automatically generates all results and visualizations.
"""

import sys
import os
import time

# Add src to path - use absolute path from script location
script_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(script_dir, 'src'))
sys.path.insert(0, script_dir)

print("=" * 80)
print("DNA SEQUENCE CLASSIFICATION - TRAINING ALL MODELS")
print("=" * 80)
print("\nThis script will:")
print("1. Train Multinomial Naive Bayes (k-mer features)")
print("2. Train CNN (one-hot encoded sequences)")
print("3. Train CNN-BiLSTM (hybrid architecture)")
print("4. Generate comparison plots and metrics")
print("\nEstimated total time: 20-30 minutes")
print("=" * 80)

input("\nPress Enter to start training...")

# Create necessary directories
os.makedirs('models', exist_ok=True)
os.makedirs('results/figures', exist_ok=True)
os.makedirs('results/metrics', exist_ok=True)

# Track timing
start_time = time.time()

# 1. Train Naive Bayes
print("\n" + "=" * 80)
print("STEP 1/4: TRAINING MULTINOMIAL NAIVE BAYES")
print("=" * 80)
nb_start = time.time()

from src.train_naive_bayes import train_naive_bayes
nb_results = train_naive_bayes()

nb_time = time.time() - nb_start
print(f"\nNaive Bayes training completed in {nb_time:.1f} seconds")

# 2. Train CNN
print("\n" + "=" * 80)
print("STEP 2/4: TRAINING CNN")
print("=" * 80)
cnn_start = time.time()

from src.train_cnn import train_cnn
cnn_results = train_cnn()

cnn_time = time.time() - cnn_start
print(f"\nCNN training completed in {cnn_time:.1f} seconds")

# 3. Train CNN-BiLSTM
print("\n" + "=" * 80)
print("STEP 3/4: TRAINING CNN-BiLSTM")
print("=" * 80)
bilstm_start = time.time()

from src.train_cnn_bilstm import train_cnn_bilstm
bilstm_results = train_cnn_bilstm()

bilstm_time = time.time() - bilstm_start
print(f"\nCNN-BiLSTM training completed in {bilstm_time:.1f} seconds")

# 4. Generate comparison plots
print("\n" + "=" * 80)
print("STEP 4/4: GENERATING COMPARISON PLOTS")
print("=" * 80)

from src.evaluation import generate_evaluation_report, plot_model_comparison

# Generate evaluation reports for each model
generate_evaluation_report(
    'Naive Bayes',
    nb_results['y_true'],
    nb_results['y_pred'],
    nb_results['y_pred_proba'],
    nb_results['class_names']
)

generate_evaluation_report(
    'CNN',
    cnn_results['y_true'],
    cnn_results['y_pred'],
    cnn_results['y_pred_proba'],
    cnn_results['class_names']
)

generate_evaluation_report(
    'CNN-BiLSTM',
    bilstm_results['y_true'],
    bilstm_results['y_pred'],
    bilstm_results['y_pred_proba'],
    bilstm_results['class_names']
)

# Generate comparison plots
plot_model_comparison()

# Plot training histories for neural models
from src.evaluation import plot_training_history

if os.path.exists('results/metrics/cnn_history.json'):
    plot_training_history(
        'results/metrics/cnn_history.json',
        'CNN',
        'results/figures/cnn_training_history.png'
    )

if os.path.exists('results/metrics/cnn_bilstm_history.json'):
    plot_training_history(
        'results/metrics/cnn_bilstm_history.json',
        'CNN-BiLSTM',
        'results/figures/cnn_bilstm_training_history.png'
    )

# Print final summary
total_time = time.time() - start_time

print("\n" + "=" * 80)
print("ALL TRAINING COMPLETE!")
print("=" * 80)

print(f"\nTiming Summary:")
print(f"  Naive Bayes: {nb_time:.1f}s")
print(f"  CNN: {cnn_time:.1f}s ({cnn_time/60:.1f} min)")
print(f"  CNN-BiLSTM: {bilstm_time:.1f}s ({bilstm_time/60:.1f} min)")
print(f"  Total: {total_time:.1f}s ({total_time/60:.1f} min)")

print(f"\nFinal Results:")
print(f"  Naive Bayes Test Accuracy: {nb_results['results']['test_accuracy']:.4f}")
print(f"  CNN Test Accuracy: {cnn_results['results']['test_accuracy']:.4f}")
print(f"  CNN-BiLSTM Test Accuracy: {bilstm_results['results']['test_accuracy']:.4f}")

# Determine best model
accuracies = {
    'Naive Bayes': nb_results['results']['test_accuracy'],
    'CNN': cnn_results['results']['test_accuracy'],
    'CNN-BiLSTM': bilstm_results['results']['test_accuracy']
}
best_model = max(accuracies, key=accuracies.get)
print(f"\nBest Model: {best_model} ({accuracies[best_model]:.4f})")

print(f"\nGenerated Files:")
print(f"  Models saved in: models/")
print(f"  Figures saved in: results/figures/")
print(f"  Metrics saved in: results/metrics/")

print("\n" + "=" * 80)
print("Next steps:")
print("1. Review results in results/figures/")
print("2. Open notebooks/dna_classification.ipynb for interactive analysis")
print("3. Generate IEEE-style report using the metrics and figures")
print("=" * 80)
