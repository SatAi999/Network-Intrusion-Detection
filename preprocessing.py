"""
Network Intrusion Detection System - Data Preprocessing Module
================================================================
This module handles preprocessing of NSL-KDD dataset for autoencoder training.
- Loads training and test datasets
- Handles categorical encoding and normalization
- Separates normal and attack traffic
- Prepares data for unsupervised learning
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
import pickle
import os


class NSLKDDPreprocessor:
    """
    Preprocessor for NSL-KDD dataset.
    Handles all preprocessing steps required for autoencoder-based intrusion detection.
    """
    
    def __init__(self):
        """Initialize the preprocessor with empty state."""
        self.label_encoders = {}
        self.scaler = MinMaxScaler()
        self.feature_columns = None
        self.categorical_columns = ['protocol_type', 'service', 'flag']
        
        # NSL-KDD column names (41 features + 1 label)
        self.column_names = [
            'duration', 'protocol_type', 'service', 'flag', 'src_bytes',
            'dst_bytes', 'land', 'wrong_fragment', 'urgent', 'hot',
            'num_failed_logins', 'logged_in', 'num_compromised', 'root_shell',
            'su_attempted', 'num_root', 'num_file_creations', 'num_shells',
            'num_access_files', 'num_outbound_cmds', 'is_host_login',
            'is_guest_login', 'count', 'srv_count', 'serror_rate',
            'srv_serror_rate', 'rerror_rate', 'srv_rerror_rate', 'same_srv_rate',
            'diff_srv_rate', 'srv_diff_host_rate', 'dst_host_count',
            'dst_host_srv_count', 'dst_host_same_srv_rate',
            'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
            'dst_host_srv_diff_host_rate', 'dst_host_serror_rate',
            'dst_host_srv_serror_rate', 'dst_host_rerror_rate',
            'dst_host_srv_rerror_rate', 'labels'
        ]
    
    def load_data(self, train_path, test_path):
        """
        Load training and test datasets from CSV files.
        
        Args:
            train_path (str): Path to training CSV file
            test_path (str): Path to test CSV file
            
        Returns:
            tuple: (train_df, test_df) DataFrames
        """
        print("Loading NSL-KDD dataset...")
        
        # Load datasets with header
        train_df = pd.read_csv(train_path, low_memory=False)
        test_df = pd.read_csv(test_path, low_memory=False)
        
        print(f"Training data shape: {train_df.shape}")
        print(f"Test data shape: {test_df.shape}")
        
        # Rename 'labels' column to 'label' if needed for consistency
        if 'labels' in train_df.columns:
            train_df = train_df.rename(columns={'labels': 'label'})
        if 'labels' in test_df.columns:
            test_df = test_df.rename(columns={'labels': 'label'})
        
        # Drop difficulty level column if present
        if 'difficulty_level' in train_df.columns:
            train_df = train_df.drop('difficulty_level', axis=1)
        if 'difficulty_level' in test_df.columns:
            test_df = test_df.drop('difficulty_level', axis=1)
        
        return train_df, test_df
    
    def encode_labels(self, train_df, test_df):
        """
        Convert attack labels to binary classification.
        
        Args:
            train_df (DataFrame): Training data
            test_df (DataFrame): Test data
            
        Returns:
            tuple: DataFrames with binary labels (0=normal, 1=attack)
        """
        print("\nEncoding labels...")
        
        # Create binary labels: normal = 0, all attacks = 1
        train_df['binary_label'] = train_df['label'].apply(
            lambda x: 0 if x.strip() == 'normal' else 1
        )
        test_df['binary_label'] = test_df['label'].apply(
            lambda x: 0 if x.strip() == 'normal' else 1
        )
        
        print(f"Training - Normal: {(train_df['binary_label']==0).sum()}, "
              f"Attack: {(train_df['binary_label']==1).sum()}")
        print(f"Test - Normal: {(test_df['binary_label']==0).sum()}, "
              f"Attack: {(test_df['binary_label']==1).sum()}")
        
        return train_df, test_df
    
    def encode_categorical_features(self, train_df, test_df):
        """
        One-hot encode categorical features.
        
        Args:
            train_df (DataFrame): Training data
            test_df (DataFrame): Test data
            
        Returns:
            tuple: DataFrames with encoded features
        """
        print("\nEncoding categorical features...")
        
        # Combine for consistent encoding
        combined = pd.concat([train_df, test_df], axis=0)
        
        # One-hot encode categorical columns
        combined_encoded = pd.get_dummies(
            combined, 
            columns=self.categorical_columns,
            prefix=self.categorical_columns,
            drop_first=False
        )
        
        # Split back
        train_encoded = combined_encoded.iloc[:len(train_df)].copy()
        test_encoded = combined_encoded.iloc[len(train_df):].copy()
        
        print(f"Features after encoding: {train_encoded.shape[1] - 2}")  # -2 for label columns
        
        return train_encoded, test_encoded
    
    def normalize_features(self, train_df, test_df):
        """
        Normalize numerical features using MinMaxScaler.
        
        Args:
            train_df (DataFrame): Training data
            test_df (DataFrame): Test data
            
        Returns:
            tuple: DataFrames with normalized features
        """
        print("\nNormalizing features...")
        
        # Separate labels
        train_labels = train_df[['label', 'binary_label']].copy()
        test_labels = test_df[['label', 'binary_label']].copy()
        
        # Drop label columns for normalization
        train_features = train_df.drop(['label', 'binary_label'], axis=1)
        test_features = test_df.drop(['label', 'binary_label'], axis=1)
        
        # Store feature columns
        self.feature_columns = train_features.columns.tolist()
        
        # Fit scaler on training data only
        train_normalized = self.scaler.fit_transform(train_features)
        test_normalized = self.scaler.transform(test_features)
        
        # Convert back to DataFrames
        train_norm_df = pd.DataFrame(
            train_normalized, 
            columns=self.feature_columns,
            index=train_df.index
        )
        test_norm_df = pd.DataFrame(
            test_normalized, 
            columns=self.feature_columns,
            index=test_df.index
        )
        
        # Add labels back
        train_norm_df = pd.concat([train_norm_df, train_labels], axis=1)
        test_norm_df = pd.concat([test_norm_df, test_labels], axis=1)
        
        print(f"Normalization complete. Feature range: [0, 1]")
        
        return train_norm_df, test_norm_df
    
    def prepare_autoencoder_data(self, train_df, test_df):
        """
        Prepare data specifically for autoencoder training.
        Training: ONLY normal traffic (unsupervised)
        Testing: Both normal and attack traffic
        
        Args:
            train_df (DataFrame): Training data
            test_df (DataFrame): Test data
            
        Returns:
            dict: Prepared data with X_train, X_test, y_test, etc.
        """
        print("\n" + "="*60)
        print("PREPARING AUTOENCODER TRAINING DATA")
        print("="*60)
        
        # Extract only NORMAL traffic for training (unsupervised)
        train_normal = train_df[train_df['binary_label'] == 0].copy()
        print(f"\nTraining samples (NORMAL only): {len(train_normal)}")
        
        # Test data contains both normal and attacks
        print(f"Test samples (Normal + Attacks): {len(test_df)}")
        
        # Separate features and labels
        X_train = train_normal.drop(['label', 'binary_label'], axis=1).values
        X_test = test_df.drop(['label', 'binary_label'], axis=1).values
        y_test = test_df['binary_label'].values
        y_test_labels = test_df['label'].values
        
        print(f"\nFinal feature dimension: {X_train.shape[1]}")
        print(f"X_train shape: {X_train.shape}")
        print(f"X_test shape: {X_test.shape}")
        print(f"y_test shape: {y_test.shape}")
        
        return {
            'X_train': X_train,
            'X_test': X_test,
            'y_test': y_test,
            'y_test_labels': y_test_labels,
            'feature_dim': X_train.shape[1],
            'feature_names': self.feature_columns
        }
    
    def save_preprocessor(self, save_dir='saved_models'):
        """
        Save scaler and feature information for future use.
        
        Args:
            save_dir (str): Directory to save preprocessor objects
        """
        os.makedirs(save_dir, exist_ok=True)
        
        # Save scaler
        with open(f'{save_dir}/scaler.pkl', 'wb') as f:
            pickle.dump(self.scaler, f)
        
        # Save feature columns
        with open(f'{save_dir}/feature_columns.pkl', 'wb') as f:
            pickle.dump(self.feature_columns, f)
        
        print(f"\nPreprocessor saved to {save_dir}/")
    
    def load_preprocessor(self, save_dir='saved_models'):
        """
        Load saved scaler and feature information.
        
        Args:
            save_dir (str): Directory containing saved preprocessor objects
        """
        # Load scaler
        with open(f'{save_dir}/scaler.pkl', 'rb') as f:
            self.scaler = pickle.load(f)
        
        # Load feature columns
        with open(f'{save_dir}/feature_columns.pkl', 'rb') as f:
            self.feature_columns = pickle.load(f)
        
        print(f"Preprocessor loaded from {save_dir}/")
    
    def full_pipeline(self, train_path, test_path, save=True):
        """
        Execute complete preprocessing pipeline.
        
        Args:
            train_path (str): Path to training data
            test_path (str): Path to test data
            save (bool): Whether to save preprocessor
            
        Returns:
            dict: Preprocessed data ready for autoencoder
        """
        print("\n" + "="*60)
        print("EXECUTING FULL PREPROCESSING PIPELINE")
        print("="*60)
        
        # Load data
        train_df, test_df = self.load_data(train_path, test_path)
        
        # Encode labels
        train_df, test_df = self.encode_labels(train_df, test_df)
        
        # Encode categorical features
        train_df, test_df = self.encode_categorical_features(train_df, test_df)
        
        # Normalize features
        train_df, test_df = self.normalize_features(train_df, test_df)
        
        # Prepare for autoencoder
        data = self.prepare_autoencoder_data(train_df, test_df)
        
        # Save preprocessor
        if save:
            self.save_preprocessor()
        
        print("\n" + "="*60)
        print("PREPROCESSING COMPLETE!")
        print("="*60)
        
        return data


def main():
    """Main function for standalone preprocessing."""
    preprocessor = NSLKDDPreprocessor()
    data = preprocessor.full_pipeline(
        train_path='data/kdd_train.csv',
        test_path='data/kdd_test.csv',
        save=True
    )
    
    print("\n📊 Data Summary:")
    print(f"  Training samples: {data['X_train'].shape[0]}")
    print(f"  Test samples: {data['X_test'].shape[0]}")
    print(f"  Feature dimension: {data['feature_dim']}")
    print(f"  Test normal: {(data['y_test']==0).sum()}")
    print(f"  Test attacks: {(data['y_test']==1).sum()}")


if __name__ == "__main__":
    main()
