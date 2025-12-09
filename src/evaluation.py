"""
Evaluation and visualization utilities for DNA sequence classification.
Generates metrics, confusion matrices, and comparison plots.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, 
    accuracy_score, precision_recall_fscore_support
)
import json
import os


def plot_confusion_matrix(y_true, y_pred, class_names, title, save_path):
    """
    Plot and save confusion matrix.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: List of class names
        title: Plot title
        save_path: Path to save figure
    """
    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Absolute counts
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                ax=ax1, cbar_kws={'label': 'Count'})
    ax1.set_title(f'{title}\n(Absolute Counts)')
    ax1.set_ylabel('True Label')
    ax1.set_xlabel('Predicted Label')
    
    # Normalized
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                ax=ax2, cbar_kws={'label': 'Proportion'})
    ax2.set_title(f'{title}\n(Normalized)')
    ax2.set_ylabel('True Label')
    ax2.set_xlabel('Predicted Label')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved confusion matrix to: {save_path}")


def plot_training_history(history_path, model_name, save_path):
    """
    Plot training history (loss and accuracy curves).
    
    Args:
        history_path: Path to JSON file with training history
        model_name: Name of the model
        save_path: Path to save figure
    """
    with open(history_path, 'r') as f:
        history = json.load(f)
    
    # Check if precision/recall metrics exist
    has_precision = 'precision' in history and 'val_precision' in history
    has_recall = 'recall' in history and 'val_recall' in history
    
    # Determine grid layout
    if has_precision and has_recall:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    else:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    epochs = range(1, len(history['loss']) + 1)
    
    # Flatten axes array for easier indexing
    if has_precision and has_recall:
        ax_loss, ax_acc, ax_prec, ax_rec = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
    else:
        ax_loss, ax_acc = axes[0], axes[1]
    
    # Loss
    ax_loss.plot(epochs, history['loss'], 'b-', label='Training Loss', linewidth=2)
    ax_loss.plot(epochs, history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
    ax_loss.set_title(f'{model_name} - Loss', fontsize=12, fontweight='bold')
    ax_loss.set_xlabel('Epoch')
    ax_loss.set_ylabel('Loss')
    ax_loss.legend()
    ax_loss.grid(True, alpha=0.3)
    
    # Accuracy
    ax_acc.plot(epochs, history['accuracy'], 'b-', label='Training Accuracy', linewidth=2)
    ax_acc.plot(epochs, history['val_accuracy'], 'r-', label='Validation Accuracy', linewidth=2)
    ax_acc.set_title(f'{model_name} - Accuracy', fontsize=12, fontweight='bold')
    ax_acc.set_xlabel('Epoch')
    ax_acc.set_ylabel('Accuracy')
    ax_acc.legend()
    ax_acc.grid(True, alpha=0.3)
    
    # Precision (if available)
    if has_precision:
        ax_prec.plot(epochs, history['precision'], 'b-', label='Training Precision', linewidth=2)
        ax_prec.plot(epochs, history['val_precision'], 'r-', label='Validation Precision', linewidth=2)
        ax_prec.set_title(f'{model_name} - Precision', fontsize=12, fontweight='bold')
        ax_prec.set_xlabel('Epoch')
        ax_prec.set_ylabel('Precision')
        ax_prec.legend()
        ax_prec.grid(True, alpha=0.3)
    
    # Recall (if available)
    if has_recall:
        ax_rec.plot(epochs, history['recall'], 'b-', label='Training Recall', linewidth=2)
        ax_rec.plot(epochs, history['val_recall'], 'r-', label='Validation Recall', linewidth=2)
        ax_rec.set_title(f'{model_name} - Recall', fontsize=12, fontweight='bold')
        ax_rec.set_xlabel('Epoch')
        ax_rec.set_ylabel('Recall')
        ax_rec.legend()
        ax_rec.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved training history to: {save_path}")


def compute_metrics(y_true, y_pred, y_pred_proba, class_names):
    """
    Compute comprehensive classification metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_pred_proba: Prediction probabilities
        class_names: List of class names
    
    Returns:
        Dictionary of metrics
    """
    # Overall metrics
    accuracy = accuracy_score(y_true, y_pred)
    
    # Per-class metrics
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=range(len(class_names))
    )
    
    # Macro averages
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average='macro'
    )
    
    # Create detailed classification report
    report = classification_report(
        y_true, y_pred, 
        target_names=class_names,
        digits=4,
        output_dict=True
    )
    
    metrics = {
        'accuracy': float(accuracy),
        'macro_precision': float(precision_macro),
        'macro_recall': float(recall_macro),
        'macro_f1': float(f1_macro),
        'per_class': {}
    }
    
    for i, class_name in enumerate(class_names):
        metrics['per_class'][class_name] = {
            'precision': float(precision[i]),
            'recall': float(recall[i]),
            'f1_score': float(f1[i]),
            'support': int(support[i])
        }
    
    return metrics, report


def plot_model_comparison(results_dir='results/metrics', save_dir='results/figures'):
    """
    Create comparison plots for all three models.
    
    Args:
        results_dir: Directory with model results JSON files
        save_dir: Directory to save comparison plots
    """
    os.makedirs(save_dir, exist_ok=True)
    
    # Load results from all models
    models_data = {}
    
    # Naive Bayes
    try:
        with open(f'{results_dir}/naive_bayes_results.json', 'r') as f:
            nb_results = json.load(f)
        models_data['Naive Bayes'] = nb_results
    except FileNotFoundError:
        print("Warning: Naive Bayes results not found")
    
    # CNN
    try:
        with open(f'{results_dir}/cnn_results.json', 'r') as f:
            cnn_results = json.load(f)
        models_data['CNN'] = cnn_results
    except FileNotFoundError:
        print("Warning: CNN results not found")
    
    # CNN-BiLSTM
    try:
        with open(f'{results_dir}/cnn_bilstm_results.json', 'r') as f:
            bilstm_results = json.load(f)
        models_data['CNN-BiLSTM'] = bilstm_results
    except FileNotFoundError:
        print("Warning: CNN-BiLSTM results not found")
    
    if not models_data:
        print("No model results found for comparison")
        return
    
    # Plot accuracy comparison
    fig, ax = plt.subplots(figsize=(10, 6))
    
    models = list(models_data.keys())
    accuracies = [models_data[m]['test_accuracy'] for m in models]
    
    bars = ax.bar(models, accuracies, color=['#3498db', '#e74c3c', '#2ecc71'][:len(models)],
                   edgecolor='black', linewidth=1.5, alpha=0.8)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}',
                ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    ax.set_ylabel('Test Accuracy', fontsize=12, fontweight='bold')
    ax.set_title('Model Comparison - Test Accuracy', fontsize=14, fontweight='bold')
    ax.set_ylim([0, 1.0])
    ax.grid(True, axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/model_comparison_accuracy.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved accuracy comparison to: {save_dir}/model_comparison_accuracy.png")


def generate_evaluation_report(model_name, y_true, y_pred, y_pred_proba, class_names,
                               save_dir='results'):
    """
    Generate complete evaluation report for a model.
    
    Args:
        model_name: Name of the model
        y_true: True labels
        y_pred: Predicted labels
        y_pred_proba: Prediction probabilities
        class_names: List of class names
        save_dir: Base directory for saving results
    """
    print(f"\n{'='*80}")
    print(f"GENERATING EVALUATION REPORT FOR {model_name.upper()}")
    print(f"{'='*80}")
    
    # Compute metrics
    metrics, report = compute_metrics(y_true, y_pred, y_pred_proba, class_names)
    
    # Print summary
    print(f"\nOverall Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro Precision: {metrics['macro_precision']:.4f}")
    print(f"Macro Recall: {metrics['macro_recall']:.4f}")
    print(f"Macro F1-Score: {metrics['macro_f1']:.4f}")
    
    print("\nPer-class metrics:")
    for class_name in class_names:
        class_metrics = metrics['per_class'][class_name]
        print(f"  {class_name:12s}: P={class_metrics['precision']:.4f}, "
              f"R={class_metrics['recall']:.4f}, F1={class_metrics['f1_score']:.4f}")
    
    # Save metrics
    metrics_dir = f'{save_dir}/metrics'
    os.makedirs(metrics_dir, exist_ok=True)
    
    metrics_file = f'{metrics_dir}/{model_name.lower().replace(" ", "_")}_metrics.json'
    with open(metrics_file, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved metrics to: {metrics_file}")
    
    # Save classification report
    report_file = f'{metrics_dir}/{model_name.lower().replace(" ", "_")}_classification_report.json'
    with open(report_file, 'w') as f:
        json.dump(report, f, indent=2)
    print(f"Saved classification report to: {report_file}")
    
    # Plot confusion matrix
    figures_dir = f'{save_dir}/figures'
    os.makedirs(figures_dir, exist_ok=True)
    
    cm_file = f'{figures_dir}/{model_name.lower().replace(" ", "_")}_confusion_matrix.png'
    plot_confusion_matrix(y_true, y_pred, class_names, model_name, cm_file)
    
    return metrics, report


if __name__ == '__main__':
    print("Evaluation utilities module")
    print("Import this module to use evaluation functions")
