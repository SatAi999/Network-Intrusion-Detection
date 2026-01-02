"""
Network Intrusion Detection System - Autoencoder Models
========================================================
This module implements Deep Autoencoder architectures for anomaly detection.
- Deep Autoencoder (DAE)
- Denoising Autoencoder (DDAE)
- Reconstruction-based anomaly detection
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import numpy as np


class DeepAutoencoder:
    """
    Deep Autoencoder for network intrusion detection.
    Learns compressed representation of normal network traffic.
    """
    
    def __init__(self, input_dim, encoding_dims=[32, 16, 8], name="deep_autoencoder"):
        """
        Initialize Deep Autoencoder architecture.
        
        Args:
            input_dim (int): Number of input features
            encoding_dims (list): Dimensions for encoder layers
            name (str): Model name
        """
        self.input_dim = input_dim
        self.encoding_dims = encoding_dims
        self.name = name
        self.model = None
        self.encoder = None
        self.decoder = None
        
        self._build_model()
    
    def _build_model(self):
        """Build the autoencoder architecture."""
        print(f"\n{'='*60}")
        print(f"BUILDING {self.name.upper()}")
        print(f"{'='*60}")
        
        # Input layer
        input_layer = layers.Input(shape=(self.input_dim,), name='input')
        
        # =====================
        # ENCODER
        # =====================
        encoded = input_layer
        for i, dim in enumerate(self.encoding_dims):
            encoded = layers.Dense(
                dim, 
                activation='relu',
                kernel_initializer='glorot_uniform',
                name=f'encoder_{i+1}'
            )(encoded)
            encoded = layers.BatchNormalization(name=f'bn_encoder_{i+1}')(encoded)
            encoded = layers.Dropout(0.2, name=f'dropout_encoder_{i+1}')(encoded)
        
        # Bottleneck (latent representation)
        bottleneck_dim = self.encoding_dims[-1]
        print(f"Bottleneck dimension: {bottleneck_dim}")
        
        # =====================
        # DECODER
        # =====================
        decoded = encoded
        for i, dim in enumerate(reversed(self.encoding_dims[:-1])):
            decoded = layers.Dense(
                dim, 
                activation='relu',
                kernel_initializer='glorot_uniform',
                name=f'decoder_{i+1}'
            )(decoded)
            decoded = layers.BatchNormalization(name=f'bn_decoder_{i+1}')(decoded)
            decoded = layers.Dropout(0.2, name=f'dropout_decoder_{i+1}')(decoded)
        
        # Output layer (reconstruction)
        output_layer = layers.Dense(
            self.input_dim, 
            activation='sigmoid',
            name='output'
        )(decoded)
        
        # =====================
        # COMPLETE MODEL
        # =====================
        self.model = models.Model(inputs=input_layer, outputs=output_layer, name=self.name)
        
        # Create encoder model (for extracting features)
        self.encoder = models.Model(inputs=input_layer, outputs=encoded, name=f'{self.name}_encoder')
        
        print(f"\n✅ Model built successfully!")
        print(f"Input dimension: {self.input_dim}")
        print(f"Encoding dimensions: {self.encoding_dims}")
        
    def compile_model(self, learning_rate=0.001):
        """
        Compile the model with optimizer and loss function.
        
        Args:
            learning_rate (float): Learning rate for Adam optimizer
        """
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
            loss='mse',  # Mean Squared Error for reconstruction
            metrics=['mae']  # Mean Absolute Error as additional metric
        )
        print(f"\n✅ Model compiled with Adam optimizer (lr={learning_rate}) and MSE loss")
    
    def summary(self):
        """Print model architecture summary."""
        print(f"\n{'='*60}")
        print(f"{self.name.upper()} ARCHITECTURE")
        print(f"{'='*60}")
        self.model.summary()
    
    def get_model(self):
        """Return the complete autoencoder model."""
        return self.model
    
    def get_encoder(self):
        """Return the encoder part only."""
        return self.encoder


class DenoisingAutoencoder(DeepAutoencoder):
    """
    Denoising Autoencoder - learns to reconstruct clean data from noisy input.
    Improves robustness and generalization.
    """
    
    def __init__(self, input_dim, encoding_dims=[32, 16, 8], noise_factor=0.1, 
                 name="denoising_autoencoder"):
        """
        Initialize Denoising Autoencoder.
        
        Args:
            input_dim (int): Number of input features
            encoding_dims (list): Dimensions for encoder layers
            noise_factor (float): Standard deviation of Gaussian noise
            name (str): Model name
        """
        self.noise_factor = noise_factor
        super().__init__(input_dim, encoding_dims, name)
    
    def add_noise(self, data):
        """
        Add Gaussian noise to input data.
        
        Args:
            data (ndarray): Clean input data
            
        Returns:
            ndarray: Noisy data
        """
        noise = np.random.normal(loc=0.0, scale=self.noise_factor, size=data.shape)
        noisy_data = data + noise
        noisy_data = np.clip(noisy_data, 0.0, 1.0)  # Keep in valid range
        return noisy_data
    
    def train_with_noise(self, X_train, X_val=None, epochs=100, batch_size=256, 
                        callbacks=None, verbose=1):
        """
        Train denoising autoencoder with noisy inputs and clean targets.
        
        Args:
            X_train (ndarray): Clean training data
            X_val (ndarray): Clean validation data
            epochs (int): Number of training epochs
            batch_size (int): Batch size
            callbacks (list): Keras callbacks
            verbose (int): Verbosity mode
            
        Returns:
            History: Training history object
        """
        print(f"\n{'='*60}")
        print(f"TRAINING DENOISING AUTOENCODER")
        print(f"{'='*60}")
        print(f"Noise factor: {self.noise_factor}")
        
        # Add noise to training data
        X_train_noisy = self.add_noise(X_train)
        
        validation_data = None
        if X_val is not None:
            X_val_noisy = self.add_noise(X_val)
            validation_data = (X_val_noisy, X_val)
        
        # Train: noisy input -> clean output
        history = self.model.fit(
            X_train_noisy, X_train,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=verbose,
            shuffle=True
        )
        
        return history


class AnomalyDetector:
    """
    Anomaly detection using reconstruction error from autoencoder.
    """
    
    def __init__(self, autoencoder_model):
        """
        Initialize anomaly detector.
        
        Args:
            autoencoder_model: Trained autoencoder model
        """
        self.model = autoencoder_model
        self.threshold = None
        self.mean_error = None
        self.std_error = None
    
    def compute_reconstruction_error(self, X):
        """
        Compute reconstruction error (MSE) for each sample.
        
        Args:
            X (ndarray): Input data
            
        Returns:
            ndarray: Reconstruction errors
        """
        predictions = self.model.predict(X, verbose=0)
        mse = np.mean(np.power(X - predictions, 2), axis=1)
        return mse
    
    def set_threshold(self, X_normal, k=3.0):
        """
        Determine anomaly threshold based on normal data distribution.
        threshold = mean + k * std_dev
        
        Args:
            X_normal (ndarray): Normal traffic data
            k (float): Number of standard deviations above mean
            
        Returns:
            float: Anomaly threshold
        """
        print(f"\n{'='*60}")
        print(f"COMPUTING ANOMALY THRESHOLD")
        print(f"{'='*60}")
        
        # Compute reconstruction errors for normal data
        errors = self.compute_reconstruction_error(X_normal)
        
        self.mean_error = np.mean(errors)
        self.std_error = np.std(errors)
        self.threshold = self.mean_error + (k * self.std_error)
        
        print(f"Mean reconstruction error: {self.mean_error:.6f}")
        print(f"Std deviation: {self.std_error:.6f}")
        print(f"Threshold (mean + {k}σ): {self.threshold:.6f}")
        
        # Statistics
        normal_above_threshold = np.sum(errors > self.threshold)
        print(f"\nNormal samples above threshold: {normal_above_threshold}/{len(errors)} "
              f"({100*normal_above_threshold/len(errors):.2f}%)")
        
        return self.threshold
    
    def predict(self, X):
        """
        Predict anomalies based on reconstruction error.
        
        Args:
            X (ndarray): Input data
            
        Returns:
            tuple: (predictions, reconstruction_errors)
                  predictions: 0=normal, 1=anomaly
        """
        if self.threshold is None:
            raise ValueError("Threshold not set! Call set_threshold() first.")
        
        errors = self.compute_reconstruction_error(X)
        predictions = (errors > self.threshold).astype(int)
        
        return predictions, errors
    
    def get_threshold_info(self):
        """Return threshold information as dictionary."""
        return {
            'threshold': self.threshold,
            'mean_error': self.mean_error,
            'std_error': self.std_error
        }


def create_callbacks(model_name, save_dir='saved_models', patience=15):
    """
    Create training callbacks for model optimization.
    
    Args:
        model_name (str): Name for saved model
        save_dir (str): Directory to save models
        patience (int): Patience for early stopping
        
    Returns:
        list: List of Keras callbacks
    """
    callbacks = [
        # Early stopping
        EarlyStopping(
            monitor='val_loss',
            patience=patience,
            restore_best_weights=True,
            verbose=1
        ),
        
        # Reduce learning rate on plateau
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=10,
            min_lr=1e-7,
            verbose=1
        ),
        
        # Model checkpoint
        ModelCheckpoint(
            filepath=f'{save_dir}/{model_name}_best.h5',
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        )
    ]
    
    return callbacks


def main():
    """Test autoencoder models with dummy data."""
    print("Testing Autoencoder Models...")
    
    # Dummy data
    input_dim = 122
    X_dummy = np.random.rand(1000, input_dim)
    
    # Test Deep Autoencoder
    print("\n" + "="*60)
    print("TESTING DEEP AUTOENCODER")
    print("="*60)
    dae = DeepAutoencoder(input_dim=input_dim)
    dae.compile_model()
    dae.summary()
    
    # Test Denoising Autoencoder
    print("\n" + "="*60)
    print("TESTING DENOISING AUTOENCODER")
    print("="*60)
    ddae = DenoisingAutoencoder(input_dim=input_dim, noise_factor=0.1)
    ddae.compile_model()
    ddae.summary()
    
    # Test Anomaly Detector
    print("\n" + "="*60)
    print("TESTING ANOMALY DETECTOR")
    print("="*60)
    detector = AnomalyDetector(dae.get_model())
    detector.set_threshold(X_dummy[:500], k=3.0)
    predictions, errors = detector.predict(X_dummy[500:])
    print(f"Predictions shape: {predictions.shape}")
    print(f"Detected anomalies: {np.sum(predictions)}/{len(predictions)}")


if __name__ == "__main__":
    main()
