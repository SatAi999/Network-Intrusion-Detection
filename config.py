"""
Configuration File - Network Intrusion Detection System
========================================================
Centralized configuration for all hyperparameters and settings.
"""

# =====================================================
# DATA CONFIGURATION
# =====================================================
DATA_CONFIG = {
    'train_path': 'data/kdd_train.csv',
    'test_path': 'data/kdd_test.csv',
    'validation_split': 0.2,
    'random_seed': 42
}

# =====================================================
# PREPROCESSING CONFIGURATION
# =====================================================
PREPROCESSING_CONFIG = {
    'categorical_features': ['protocol_type', 'service', 'flag'],
    'normalization_method': 'minmax',  # 'minmax' or 'standard'
    'handle_missing': 'drop',  # 'drop' or 'fill'
}

# =====================================================
# MODEL ARCHITECTURE CONFIGURATION
# =====================================================
MODEL_CONFIG = {
    # Deep Autoencoder
    'deep_autoencoder': {
        'encoding_dims': [64, 32, 16, 8],
        'activation': 'relu',
        'output_activation': 'sigmoid',
        'use_batch_norm': True,
        'use_dropout': True,
        'dropout_rate': 0.2,
        'kernel_initializer': 'glorot_uniform'
    },
    
    # Denoising Autoencoder
    'denoising_autoencoder': {
        'encoding_dims': [64, 32, 16, 8],
        'activation': 'relu',
        'output_activation': 'sigmoid',
        'use_batch_norm': True,
        'use_dropout': True,
        'dropout_rate': 0.2,
        'kernel_initializer': 'glorot_uniform',
        'noise_factor': 0.1,
        'noise_type': 'gaussian'  # 'gaussian' or 'salt_pepper'
    }
}

# =====================================================
# TRAINING CONFIGURATION
# =====================================================
TRAINING_CONFIG = {
    # Optimizer settings
    'optimizer': 'adam',
    'learning_rate': 0.001,
    'loss_function': 'mse',
    'metrics': ['mae'],
    
    # Training parameters
    'epochs': 100,
    'batch_size': 256,
    'shuffle': True,
    'verbose': 1,
    
    # Callbacks
    'early_stopping': {
        'enabled': True,
        'monitor': 'val_loss',
        'patience': 15,
        'restore_best_weights': True
    },
    'reduce_lr': {
        'enabled': True,
        'monitor': 'val_loss',
        'factor': 0.5,
        'patience': 10,
        'min_lr': 1e-7
    },
    'model_checkpoint': {
        'enabled': True,
        'monitor': 'val_loss',
        'save_best_only': True
    }
}

# =====================================================
# ANOMALY DETECTION CONFIGURATION
# =====================================================
DETECTION_CONFIG = {
    'threshold_method': 'statistical',  # 'statistical' or 'percentile'
    'threshold_k': 3.0,  # For statistical method (mean + k*std)
    'threshold_percentile': 95,  # For percentile method
    'reconstruction_metric': 'mse'  # 'mse' or 'mae'
}

# =====================================================
# EVALUATION CONFIGURATION
# =====================================================
EVALUATION_CONFIG = {
    'metrics': [
        'accuracy',
        'precision',
        'recall',
        'f1_score',
        'roc_auc'
    ],
    'plot_confusion_matrix': True,
    'plot_roc_curve': True,
    'plot_precision_recall': True,
    'plot_error_distribution': True,
    'save_predictions': True
}

# =====================================================
# VISUALIZATION CONFIGURATION
# =====================================================
VISUALIZATION_CONFIG = {
    'figure_size': (12, 6),
    'dpi': 300,
    'style': 'seaborn',
    'color_palette': 'deep',
    'font_size': 12,
    'save_format': 'png'  # 'png', 'pdf', or 'svg'
}

# =====================================================
# PATHS CONFIGURATION
# =====================================================
PATHS_CONFIG = {
    'data_dir': 'data',
    'models_dir': 'saved_models',
    'results_dir': 'results',
    'logs_dir': 'logs'
}

# =====================================================
# STREAMLIT DASHBOARD CONFIGURATION
# =====================================================
DASHBOARD_CONFIG = {
    'title': 'Network Intrusion Detection System',
    'page_icon': '🔒',
    'layout': 'wide',
    'default_model': 'deep_autoencoder',
    'max_upload_size': 200,  # MB
    'show_model_info': True,
    'show_metrics': True
}

# =====================================================
# LOGGING CONFIGURATION
# =====================================================
LOGGING_CONFIG = {
    'level': 'INFO',  # 'DEBUG', 'INFO', 'WARNING', 'ERROR'
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'save_to_file': True,
    'log_file': 'logs/nids.log'
}

# =====================================================
# HELPER FUNCTIONS
# =====================================================

def get_config(config_name):
    """
    Get configuration by name.
    
    Args:
        config_name (str): Name of configuration
        
    Returns:
        dict: Configuration dictionary
    """
    configs = {
        'data': DATA_CONFIG,
        'preprocessing': PREPROCESSING_CONFIG,
        'model': MODEL_CONFIG,
        'training': TRAINING_CONFIG,
        'detection': DETECTION_CONFIG,
        'evaluation': EVALUATION_CONFIG,
        'visualization': VISUALIZATION_CONFIG,
        'paths': PATHS_CONFIG,
        'dashboard': DASHBOARD_CONFIG,
        'logging': LOGGING_CONFIG
    }
    
    return configs.get(config_name, {})


def print_config(config_name=None):
    """
    Print configuration.
    
    Args:
        config_name (str): Name of specific config, or None for all
    """
    if config_name:
        config = get_config(config_name)
        print(f"\n{'='*60}")
        print(f"{config_name.upper()} CONFIGURATION")
        print(f"{'='*60}")
        for key, value in config.items():
            print(f"{key}: {value}")
    else:
        print("\n" + "="*60)
        print("ALL CONFIGURATIONS")
        print("="*60)
        for name in ['data', 'preprocessing', 'model', 'training', 
                     'detection', 'evaluation', 'visualization', 
                     'paths', 'dashboard', 'logging']:
            print_config(name)


if __name__ == "__main__":
    print_config()
