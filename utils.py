"""
Network Intrusion Detection System - Utility Functions
=======================================================
Helper functions for visualization, metrics, and data handling.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report, 
    roc_curve, auc, precision_recall_curve,
    accuracy_score, precision_score, recall_score, f1_score
)
import json
import os


def plot_training_history(history, model_name, save_dir='results'):
    """
    Plot training and validation loss curves.
    
    Args:
        history: Keras training history object
        model_name (str): Name of the model
        save_dir (str): Directory to save plots
    """
    os.makedirs(save_dir, exist_ok=True)
    
    fig, ax = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss plot
    ax[0].plot(history.history['loss'], label='Training Loss', linewidth=2)
    ax[0].plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    ax[0].set_xlabel('Epoch', fontsize=12)
    ax[0].set_ylabel('Loss (MSE)', fontsize=12)
    ax[0].set_title(f'{model_name} - Training & Validation Loss', fontsize=14, fontweight='bold')
    ax[0].legend(fontsize=10)
    ax[0].grid(True, alpha=0.3)
    
    # MAE plot
    if 'mae' in history.history:
        ax[1].plot(history.history['mae'], label='Training MAE', linewidth=2)
        ax[1].plot(history.history['val_mae'], label='Validation MAE', linewidth=2)
        ax[1].set_xlabel('Epoch', fontsize=12)
        ax[1].set_ylabel('MAE', fontsize=12)
        ax[1].set_title(f'{model_name} - Mean Absolute Error', fontsize=14, fontweight='bold')
        ax[1].legend(fontsize=10)
        ax[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    save_path = f'{save_dir}/{model_name}_training_history.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Training history saved to: {save_path}")
    plt.close()


def plot_reconstruction_error_distribution(errors_normal, errors_attack, threshold, 
                                           model_name, save_dir='results'):
    """
    Plot distribution of reconstruction errors for normal vs attack traffic.
    
    Args:
        errors_normal (array): Reconstruction errors for normal samples
        errors_attack (array): Reconstruction errors for attack samples
        threshold (float): Anomaly detection threshold
        model_name (str): Name of the model
        save_dir (str): Directory to save plots
    """
    os.makedirs(save_dir, exist_ok=True)
    
    plt.figure(figsize=(12, 6))
    
    # Plot distributions
    plt.hist(errors_normal, bins=50, alpha=0.6, label='Normal Traffic', 
             color='green', edgecolor='black')
    plt.hist(errors_attack, bins=50, alpha=0.6, label='Attack Traffic', 
             color='red', edgecolor='black')
    
    # Add threshold line
    plt.axvline(threshold, color='blue', linestyle='--', linewidth=2, 
                label=f'Threshold = {threshold:.4f}')
    
    plt.xlabel('Reconstruction Error (MSE)', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title(f'{model_name} - Reconstruction Error Distribution', 
              fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    
    save_path = f'{save_dir}/{model_name}_error_distribution.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Error distribution saved to: {save_path}")
    plt.close()


def plot_confusion_matrix(y_true, y_pred, model_name, save_dir='results'):
    """
    Plot confusion matrix.
    
    Args:
        y_true (array): True labels
        y_pred (array): Predicted labels
        model_name (str): Name of the model
        save_dir (str): Directory to save plots
    """
    os.makedirs(save_dir, exist_ok=True)
    
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
                xticklabels=['Normal', 'Attack'],
                yticklabels=['Normal', 'Attack'],
                annot_kws={'fontsize': 14})
    
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.title(f'{model_name} - Confusion Matrix', fontsize=14, fontweight='bold')
    
    save_path = f'{save_dir}/{model_name}_confusion_matrix.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Confusion matrix saved to: {save_path}")
    plt.close()
    
    return cm


def plot_roc_curve(y_true, y_scores, model_name, save_dir='results'):
    """
    Plot ROC curve and calculate AUC.
    
    Args:
        y_true (array): True labels
        y_scores (array): Reconstruction errors (higher = more anomalous)
        model_name (str): Name of the model
        save_dir (str): Directory to save plots
        
    Returns:
        float: AUC score
    """
    os.makedirs(save_dir, exist_ok=True)
    
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
             label='Random Classifier')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title(f'{model_name} - ROC Curve', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(True, alpha=0.3)
    
    save_path = f'{save_dir}/{model_name}_roc_curve.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ ROC curve saved to: {save_path}")
    plt.close()
    
    return roc_auc


def plot_precision_recall_curve(y_true, y_scores, model_name, save_dir='results'):
    """
    Plot Precision-Recall curve.
    
    Args:
        y_true (array): True labels
        y_scores (array): Reconstruction errors
        model_name (str): Name of the model
        save_dir (str): Directory to save plots
    """
    os.makedirs(save_dir, exist_ok=True)
    
    precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
    
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='purple', lw=2)
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title(f'{model_name} - Precision-Recall Curve', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    
    save_path = f'{save_dir}/{model_name}_precision_recall_curve.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Precision-Recall curve saved to: {save_path}")
    plt.close()


def calculate_metrics(y_true, y_pred, y_scores=None):
    """
    Calculate comprehensive classification metrics.
    
    Args:
        y_true (array): True labels
        y_pred (array): Predicted labels
        y_scores (array): Prediction scores (optional, for AUC)
        
    Returns:
        dict: Dictionary of metrics
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'recall': recall_score(y_true, y_pred, zero_division=0),
        'f1_score': f1_score(y_true, y_pred, zero_division=0)
    }
    
    if y_scores is not None:
        fpr, tpr, _ = roc_curve(y_true, y_scores)
        metrics['auc'] = auc(fpr, tpr)
    
    return metrics


def print_metrics(metrics, model_name):
    """
    Print metrics in a formatted table.
    
    Args:
        metrics (dict): Dictionary of metrics
        model_name (str): Name of the model
    """
    print(f"\n{'='*60}")
    print(f"{model_name.upper()} - PERFORMANCE METRICS")
    print(f"{'='*60}")
    print(f"{'Metric':<20} {'Value':>15}")
    print(f"{'-'*60}")
    for metric, value in metrics.items():
        print(f"{metric.replace('_', ' ').title():<20} {value:>15.4f}")
    print(f"{'='*60}\n")


def save_metrics(metrics, model_name, save_dir='results'):
    """
    Save metrics to JSON file.
    
    Args:
        metrics (dict): Dictionary of metrics
        model_name (str): Name of the model
        save_dir (str): Directory to save metrics
    """
    os.makedirs(save_dir, exist_ok=True)
    
    save_path = f'{save_dir}/{model_name}_metrics.json'
    with open(save_path, 'w') as f:
        json.dump(metrics, f, indent=4)
    
    print(f"✅ Metrics saved to: {save_path}")


def print_classification_report(y_true, y_pred, model_name):
    """
    Print detailed classification report.
    
    Args:
        y_true (array): True labels
        y_pred (array): Predicted labels
        model_name (str): Name of the model
    """
    print(f"\n{'='*60}")
    print(f"{model_name.upper()} - CLASSIFICATION REPORT")
    print(f"{'='*60}")
    print(classification_report(y_true, y_pred, 
                                target_names=['Normal', 'Attack'],
                                digits=4))
    print(f"{'='*60}\n")


def create_comparison_plot(metrics_dict, save_dir='results'):
    """
    Create comparison plot for multiple models.
    
    Args:
        metrics_dict (dict): Dictionary of {model_name: metrics}
        save_dir (str): Directory to save plots
    """
    os.makedirs(save_dir, exist_ok=True)
    
    models = list(metrics_dict.keys())
    metric_names = ['accuracy', 'precision', 'recall', 'f1_score']
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(metric_names))
    width = 0.35
    
    if len(models) == 2:
        for i, model in enumerate(models):
            values = [metrics_dict[model].get(m, 0) for m in metric_names]
            ax.bar(x + i*width, values, width, label=model, alpha=0.8)
    else:
        values = [metrics_dict[models[0]].get(m, 0) for m in metric_names]
        ax.bar(x, values, width*2, label=models[0], alpha=0.8)
    
    ax.set_xlabel('Metrics', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x + width/2 if len(models)==2 else x)
    ax.set_xticklabels([m.replace('_', ' ').title() for m in metric_names])
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim([0, 1.1])
    
    save_path = f'{save_dir}/model_comparison.png'
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Model comparison saved to: {save_path}")
    plt.close()


def plot_model_architecture(model, model_name, save_dir='results'):
    """
    Save model architecture diagram.
    
    Args:
        model: Keras model
        model_name (str): Name of the model
        save_dir (str): Directory to save diagram
    """
    try:
        from tensorflow.keras.utils import plot_model
        os.makedirs(save_dir, exist_ok=True)
        
        save_path = f'{save_dir}/{model_name}_architecture.png'
        plot_model(model, to_file=save_path, show_shapes=True, 
                   show_layer_names=True, dpi=150)
        print(f"✅ Model architecture saved to: {save_path}")
    except Exception as e:
        print(f"⚠️  Could not save model architecture: {e}")


def main():
    """Test utility functions."""
    print("Testing utility functions...")
    
    # Dummy data
    y_true = np.array([0]*500 + [1]*500)
    y_pred = np.array([0]*450 + [1]*50 + [0]*50 + [1]*450)
    y_scores = np.concatenate([np.random.rand(500)*0.3, np.random.rand(500)*0.7 + 0.3])
    
    # Test metrics
    metrics = calculate_metrics(y_true, y_pred, y_scores)
    print_metrics(metrics, "Test Model")
    
    # Test plots
    plot_confusion_matrix(y_true, y_pred, "Test Model")
    plot_roc_curve(y_true, y_scores, "Test Model")
    
    print("\n✅ All utility functions tested successfully!")


if __name__ == "__main__":
    main()
