"""
Network Intrusion Detection System - Training Module
=====================================================
Train Deep Autoencoder and Denoising Autoencoder on NSL-KDD dataset.
"""

import numpy as np
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Suppress TensorFlow warnings

from preprocessing import NSLKDDPreprocessor
from autoencoder_model import (
    DeepAutoencoder, DenoisingAutoencoder, 
    AnomalyDetector, create_callbacks
)
from utils import plot_training_history, plot_model_architecture
from sklearn.model_selection import train_test_split
import argparse


def train_deep_autoencoder(data, config):
    """
    Train Deep Autoencoder on normal traffic.
    
    Args:
        data (dict): Preprocessed data dictionary
        config (dict): Training configuration
        
    Returns:
        tuple: (trained_model, detector, history)
    """
    print("\n" + "="*70)
    print("TRAINING DEEP AUTOENCODER")
    print("="*70)
    
    # Extract training data (normal only)
    X_train = data['X_train']
    input_dim = data['feature_dim']
    
    # Split for validation
    X_train_split, X_val_split = train_test_split(
        X_train, 
        test_size=0.2, 
        random_state=42
    )
    
    print(f"\nTraining samples: {X_train_split.shape[0]}")
    print(f"Validation samples: {X_val_split.shape[0]}")
    
    # Build model
    autoencoder = DeepAutoencoder(
        input_dim=input_dim,
        encoding_dims=config['encoding_dims'],
        name="deep_autoencoder"
    )
    autoencoder.compile_model(learning_rate=config['learning_rate'])
    autoencoder.summary()
    
    # Plot architecture
    plot_model_architecture(
        autoencoder.get_model(), 
        "deep_autoencoder",
        save_dir='results'
    )
    
    # Create callbacks
    callbacks = create_callbacks(
        model_name='deep_autoencoder',
        save_dir='saved_models',
        patience=config['patience']
    )
    
    # Train model
    print(f"\n{'='*70}")
    print("STARTING TRAINING")
    print(f"{'='*70}\n")
    
    history = autoencoder.get_model().fit(
        X_train_split, X_train_split,
        validation_data=(X_val_split, X_val_split),
        epochs=config['epochs'],
        batch_size=config['batch_size'],
        callbacks=callbacks,
        verbose=1,
        shuffle=True
    )
    
    # Save final model
    model_path = 'saved_models/deep_autoencoder.h5'
    autoencoder.get_model().save(model_path)
    print(f"\n✅ Model saved to: {model_path}")
    
    # Plot training history
    plot_training_history(history, "Deep Autoencoder", save_dir='results')
    
    # Create anomaly detector and set threshold
    detector = AnomalyDetector(autoencoder.get_model())
    detector.set_threshold(X_train, k=config['threshold_k'])
    
    return autoencoder, detector, history


def train_denoising_autoencoder(data, config):
    """
    Train Denoising Autoencoder on normal traffic.
    
    Args:
        data (dict): Preprocessed data dictionary
        config (dict): Training configuration
        
    Returns:
        tuple: (trained_model, detector, history)
    """
    print("\n" + "="*70)
    print("TRAINING DENOISING AUTOENCODER")
    print("="*70)
    
    # Extract training data (normal only)
    X_train = data['X_train']
    input_dim = data['feature_dim']
    
    # Split for validation
    X_train_split, X_val_split = train_test_split(
        X_train, 
        test_size=0.2, 
        random_state=42
    )
    
    print(f"\nTraining samples: {X_train_split.shape[0]}")
    print(f"Validation samples: {X_val_split.shape[0]}")
    
    # Build model
    denoising_ae = DenoisingAutoencoder(
        input_dim=input_dim,
        encoding_dims=config['encoding_dims'],
        noise_factor=config['noise_factor'],
        name="denoising_autoencoder"
    )
    denoising_ae.compile_model(learning_rate=config['learning_rate'])
    denoising_ae.summary()
    
    # Plot architecture
    plot_model_architecture(
        denoising_ae.get_model(), 
        "denoising_autoencoder",
        save_dir='results'
    )
    
    # Create callbacks
    callbacks = create_callbacks(
        model_name='denoising_autoencoder',
        save_dir='saved_models',
        patience=config['patience']
    )
    
    # Train with noise
    print(f"\n{'='*70}")
    print("STARTING TRAINING (with Gaussian noise)")
    print(f"{'='*70}\n")
    
    history = denoising_ae.train_with_noise(
        X_train=X_train_split,
        X_val=X_val_split,
        epochs=config['epochs'],
        batch_size=config['batch_size'],
        callbacks=callbacks,
        verbose=1
    )
    
    # Save final model
    model_path = 'saved_models/denoising_autoencoder.h5'
    denoising_ae.get_model().save(model_path)
    print(f"\n✅ Model saved to: {model_path}")
    
    # Plot training history
    plot_training_history(history, "Denoising Autoencoder", save_dir='results')
    
    # Create anomaly detector and set threshold
    detector = AnomalyDetector(denoising_ae.get_model())
    detector.set_threshold(X_train, k=config['threshold_k'])
    
    return denoising_ae, detector, history


def main():
    """Main training pipeline."""
    parser = argparse.ArgumentParser(description='Train Autoencoder for Intrusion Detection')
    parser.add_argument('--model', type=str, default='both', 
                       choices=['deep', 'denoising', 'both'],
                       help='Model to train: deep, denoising, or both')
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=256,
                       help='Batch size for training')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                       help='Learning rate for Adam optimizer')
    parser.add_argument('--noise_factor', type=float, default=0.1,
                       help='Noise factor for denoising autoencoder')
    parser.add_argument('--threshold_k', type=float, default=3.0,
                       help='Threshold multiplier (mean + k*std)')
    
    args = parser.parse_args()
    
    # Create directories
    os.makedirs('results', exist_ok=True)
    os.makedirs('saved_models', exist_ok=True)
    
    # Configuration
    config = {
        'encoding_dims': [64, 32, 16, 8],  # Enhanced architecture
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'learning_rate': args.learning_rate,
        'noise_factor': args.noise_factor,
        'threshold_k': args.threshold_k,
        'patience': 15
    }
    
    print("\n" + "="*70)
    print("AUTOENCODER-BASED NETWORK INTRUSION DETECTION SYSTEM")
    print("="*70)
    print("\n📋 TRAINING CONFIGURATION:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    
    # Step 1: Preprocess data
    print("\n" + "="*70)
    print("STEP 1: DATA PREPROCESSING")
    print("="*70)
    
    preprocessor = NSLKDDPreprocessor()
    data = preprocessor.full_pipeline(
        train_path='data/kdd_train.csv',
        test_path='data/kdd_test.csv',
        save=True
    )
    
    # Step 2: Train models
    results = {}
    
    if args.model in ['deep', 'both']:
        print("\n" + "="*70)
        print("STEP 2a: TRAINING DEEP AUTOENCODER")
        print("="*70)
        
        dae, dae_detector, dae_history = train_deep_autoencoder(data, config)
        results['deep_autoencoder'] = {
            'model': dae,
            'detector': dae_detector,
            'history': dae_history
        }
    
    if args.model in ['denoising', 'both']:
        print("\n" + "="*70)
        print("STEP 2b: TRAINING DENOISING AUTOENCODER")
        print("="*70)
        
        ddae, ddae_detector, ddae_history = train_denoising_autoencoder(data, config)
        results['denoising_autoencoder'] = {
            'model': ddae,
            'detector': ddae_detector,
            'history': ddae_history
        }
    
    # Save threshold information
    print("\n" + "="*70)
    print("SAVING THRESHOLD INFORMATION")
    print("="*70)
    
    import pickle
    for model_name, result in results.items():
        threshold_info = result['detector'].get_threshold_info()
        threshold_path = f'saved_models/{model_name}_threshold.pkl'
        with open(threshold_path, 'wb') as f:
            pickle.dump(threshold_info, f)
        print(f"✅ Threshold saved: {threshold_path}")
    
    # Training summary
    print("\n" + "="*70)
    print("TRAINING COMPLETE!")
    print("="*70)
    print("\n📁 Generated Files:")
    print("  Models:")
    for model_name in results.keys():
        print(f"    - saved_models/{model_name}.h5")
        print(f"    - saved_models/{model_name}_best.h5")
        print(f"    - saved_models/{model_name}_threshold.pkl")
    print("\n  Plots:")
    for model_name in results.keys():
        print(f"    - results/{model_name}_training_history.png")
        print(f"    - results/{model_name}_architecture.png")
    print("\n  Preprocessor:")
    print("    - saved_models/scaler.pkl")
    print("    - saved_models/feature_columns.pkl")
    
    print("\n🎯 Next Step: Run evaluate.py to assess model performance")
    
    return results


if __name__ == "__main__":
    main()
