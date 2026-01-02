"""
Network Intrusion Detection System - Evaluation Module
=======================================================
Evaluate trained autoencoder models on test data.
Compute metrics, generate visualizations, and analyze performance.
"""

import numpy as np
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

from tensorflow import keras
from preprocessing import NSLKDDPreprocessor
from autoencoder_model import AnomalyDetector
from utils import (
    plot_confusion_matrix, plot_roc_curve, plot_precision_recall_curve,
    plot_reconstruction_error_distribution, calculate_metrics,
    print_metrics, save_metrics, print_classification_report,
    create_comparison_plot
)
import pickle
import argparse
import pandas as pd


def load_model_and_threshold(model_name, model_dir='saved_models'):
    """
    Load trained model and its threshold information.
    
    Args:
        model_name (str): Name of the model
        model_dir (str): Directory containing saved models
        
    Returns:
        tuple: (model, detector)
    """
    print(f"\n{'='*60}")
    print(f"LOADING {model_name.upper()}")
    print(f"{'='*60}")
    
    # Load model
    model_path = f'{model_dir}/{model_name}.h5'
    model = keras.models.load_model(model_path, compile=False)
    print(f"✅ Model loaded from: {model_path}")
    
    # Load threshold
    threshold_path = f'{model_dir}/{model_name}_threshold.pkl'
    with open(threshold_path, 'rb') as f:
        threshold_info = pickle.load(f)
    
    # Create detector
    detector = AnomalyDetector(model)
    detector.threshold = threshold_info['threshold']
    detector.mean_error = threshold_info['mean_error']
    detector.std_error = threshold_info['std_error']
    
    print(f"✅ Threshold loaded: {detector.threshold:.6f}")
    
    return model, detector


def evaluate_model(model_name, data, save_dir='results'):
    """
    Evaluate a single model on test data.
    
    Args:
        model_name (str): Name of the model
        data (dict): Preprocessed data dictionary
        save_dir (str): Directory to save results
        
    Returns:
        dict: Evaluation metrics
    """
    print("\n" + "="*70)
    print(f"EVALUATING {model_name.upper()}")
    print("="*70)
    
    # Load model and detector
    model, detector = load_model_and_threshold(model_name)
    
    # Extract test data
    X_test = data['X_test']
    y_test = data['y_test']
    
    print(f"\nTest samples: {len(X_test)}")
    print(f"  Normal: {(y_test==0).sum()}")
    print(f"  Attack: {(y_test==1).sum()}")
    
    # Predict on test data
    print(f"\n{'='*60}")
    print("COMPUTING PREDICTIONS")
    print(f"{'='*60}")
    
    y_pred, reconstruction_errors = detector.predict(X_test)
    
    print(f"\nPredicted:")
    print(f"  Normal: {(y_pred==0).sum()}")
    print(f"  Attack: {(y_pred==1).sum()}")
    
    # Calculate metrics
    metrics = calculate_metrics(y_test, y_pred, reconstruction_errors)
    
    # Print results
    print_metrics(metrics, model_name)
    print_classification_report(y_test, y_pred, model_name)
    
    # Save metrics
    save_metrics(metrics, model_name, save_dir)
    
    # Generate visualizations
    print(f"\n{'='*60}")
    print("GENERATING VISUALIZATIONS")
    print(f"{'='*60}\n")
    
    # Confusion matrix
    cm = plot_confusion_matrix(y_test, y_pred, model_name, save_dir)
    
    # ROC curve
    roc_auc = plot_roc_curve(y_test, reconstruction_errors, model_name, save_dir)
    metrics['roc_auc'] = roc_auc
    
    # Precision-Recall curve
    plot_precision_recall_curve(y_test, reconstruction_errors, model_name, save_dir)
    
    # Reconstruction error distribution
    errors_normal = reconstruction_errors[y_test == 0]
    errors_attack = reconstruction_errors[y_test == 1]
    plot_reconstruction_error_distribution(
        errors_normal, errors_attack, detector.threshold,
        model_name, save_dir
    )
    
    # Detailed analysis
    print(f"\n{'='*60}")
    print("DETAILED ANALYSIS")
    print(f"{'='*60}")
    
    print("\n📊 Reconstruction Error Statistics:")
    print(f"\nNormal Traffic:")
    print(f"  Mean: {np.mean(errors_normal):.6f}")
    print(f"  Std:  {np.std(errors_normal):.6f}")
    print(f"  Min:  {np.min(errors_normal):.6f}")
    print(f"  Max:  {np.max(errors_normal):.6f}")
    
    print(f"\nAttack Traffic:")
    print(f"  Mean: {np.mean(errors_attack):.6f}")
    print(f"  Std:  {np.std(errors_attack):.6f}")
    print(f"  Min:  {np.min(errors_attack):.6f}")
    print(f"  Max:  {np.max(errors_attack):.6f}")
    
    print(f"\n🎯 Threshold: {detector.threshold:.6f}")
    print(f"   Mean + 3σ = {detector.mean_error:.6f} + 3×{detector.std_error:.6f}")
    
    # False positives and negatives
    fp = np.sum((y_test == 0) & (y_pred == 1))
    fn = np.sum((y_test == 1) & (y_pred == 0))
    tp = np.sum((y_test == 1) & (y_pred == 1))
    tn = np.sum((y_test == 0) & (y_pred == 0))
    
    print(f"\n📈 Confusion Matrix Breakdown:")
    print(f"  True Positives (TP):  {tp:6d} (Correctly detected attacks)")
    print(f"  True Negatives (TN):  {tn:6d} (Correctly identified normal)")
    print(f"  False Positives (FP): {fp:6d} (Normal flagged as attack)")
    print(f"  False Negatives (FN): {fn:6d} (Missed attacks)")
    
    return metrics


def compare_models(metrics_list, model_names, save_dir='results'):
    """
    Compare multiple models.
    
    Args:
        metrics_list (list): List of metric dictionaries
        model_names (list): List of model names
        save_dir (str): Directory to save comparison
    """
    print("\n" + "="*70)
    print("MODEL COMPARISON")
    print("="*70)
    
    # Create comparison DataFrame
    df = pd.DataFrame(metrics_list, index=model_names)
    df = df.round(4)
    
    print("\n" + df.to_string())
    
    # Save comparison
    comparison_path = f'{save_dir}/model_comparison.csv'
    df.to_csv(comparison_path)
    print(f"\n✅ Comparison saved to: {comparison_path}")
    
    # Create comparison plot
    metrics_dict = {name: metrics for name, metrics in zip(model_names, metrics_list)}
    create_comparison_plot(metrics_dict, save_dir)
    
    # Determine best model
    best_model_idx = df['f1_score'].idxmax()
    print(f"\n🏆 BEST MODEL: {best_model_idx}")
    print(f"   F1-Score: {df.loc[best_model_idx, 'f1_score']:.4f}")


def generate_evaluation_report(metrics_dict, save_dir='results'):
    """
    Generate comprehensive evaluation report.
    
    Args:
        metrics_dict (dict): Dictionary of {model_name: metrics}
        save_dir (str): Directory to save report
    """
    report_path = f'{save_dir}/evaluation_report.txt'
    
    with open(report_path, 'w') as f:
        f.write("="*70 + "\n")
        f.write("AUTOENCODER-BASED NETWORK INTRUSION DETECTION SYSTEM\n")
        f.write("EVALUATION REPORT\n")
        f.write("="*70 + "\n\n")
        
        for model_name, metrics in metrics_dict.items():
            f.write(f"\n{model_name.upper()}\n")
            f.write("-"*70 + "\n")
            for metric, value in metrics.items():
                f.write(f"{metric.replace('_', ' ').title():<20} {value:.4f}\n")
            f.write("\n")
        
        f.write("="*70 + "\n")
        f.write("END OF REPORT\n")
        f.write("="*70 + "\n")
    
    print(f"\n✅ Evaluation report saved to: {report_path}")


def main():
    """Main evaluation pipeline."""
    parser = argparse.ArgumentParser(description='Evaluate Autoencoder Models')
    parser.add_argument('--model', type=str, default='both',
                       choices=['deep', 'denoising', 'both'],
                       help='Model to evaluate: deep, denoising, or both')
    
    args = parser.parse_args()
    
    print("\n" + "="*70)
    print("AUTOENCODER-BASED NETWORK INTRUSION DETECTION SYSTEM")
    print("MODEL EVALUATION")
    print("="*70)
    
    # Create results directory
    os.makedirs('results', exist_ok=True)
    
    # Load preprocessed data
    print("\n" + "="*70)
    print("LOADING PREPROCESSED DATA")
    print("="*70)
    
    preprocessor = NSLKDDPreprocessor()
    data = preprocessor.full_pipeline(
        train_path='data/kdd_train.csv',
        test_path='data/kdd_test.csv',
        save=False
    )
    
    # Evaluate models
    metrics_dict = {}
    model_names = []
    metrics_list = []
    
    if args.model in ['deep', 'both']:
        metrics = evaluate_model('deep_autoencoder', data)
        metrics_dict['Deep Autoencoder'] = metrics
        model_names.append('Deep Autoencoder')
        metrics_list.append(metrics)
    
    if args.model in ['denoising', 'both']:
        metrics = evaluate_model('denoising_autoencoder', data)
        metrics_dict['Denoising Autoencoder'] = metrics
        model_names.append('Denoising Autoencoder')
        metrics_list.append(metrics)
    
    # Compare models if both evaluated
    if len(metrics_dict) > 1:
        compare_models(metrics_list, model_names)
    
    # Generate report
    generate_evaluation_report(metrics_dict)
    
    # Summary
    print("\n" + "="*70)
    print("EVALUATION COMPLETE!")
    print("="*70)
    print("\n📁 Generated Files:")
    print("\n  Metrics:")
    for model_name in metrics_dict.keys():
        safe_name = model_name.lower().replace(' ', '_')
        print(f"    - results/{safe_name}_metrics.json")
    
    print("\n  Visualizations:")
    for model_name in metrics_dict.keys():
        safe_name = model_name.lower().replace(' ', '_')
        print(f"    - results/{safe_name}_confusion_matrix.png")
        print(f"    - results/{safe_name}_roc_curve.png")
        print(f"    - results/{safe_name}_precision_recall_curve.png")
        print(f"    - results/{safe_name}_error_distribution.png")
    
    if len(metrics_dict) > 1:
        print("\n  Comparison:")
        print("    - results/model_comparison.csv")
        print("    - results/model_comparison.png")
    
    print("\n  Report:")
    print("    - results/evaluation_report.txt")
    
    print("\n" + "="*70)
    print("🎉 PROJECT COMPLETE!")
    print("="*70)
    print("\nYou can now:")
    print("  1. Review results in the 'results/' directory")
    print("  2. Run the Streamlit app: streamlit run app.py")
    print("  3. Use saved models for real-time detection")


if __name__ == "__main__":
    main()
