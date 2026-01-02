"""
NSL-KDD Network Intrusion Detection System - Streamlit Dashboard
==================================================================
Fully functional dashboard for intrusion detection using trained Autoencoders.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow import keras
import pickle
import os
import json

# Suppress warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import warnings
warnings.filterwarnings('ignore')

from preprocessing import NSLKDDPreprocessor

# Page configuration
st.set_page_config(
    page_title="NSL-KDD Intrusion Detection",
    page_icon="🛡️",
    layout="wide"
)


@st.cache_resource
def load_everything():
    """Load models, preprocessor, and metrics."""
    try:
        # Load Deep Autoencoder
        deep_model = keras.models.load_model('saved_models/deep_autoencoder.h5', compile=False)
        with open('saved_models/deep_autoencoder_threshold.pkl', 'rb') as f:
            deep_threshold = pickle.load(f)
        
        # Load Denoising Autoencoder  
        denoising_model = keras.models.load_model('saved_models/denoising_autoencoder.h5', compile=False)
        with open('saved_models/denoising_autoencoder_threshold.pkl', 'rb') as f:
            denoising_threshold = pickle.load(f)
        
        # Load preprocessor
        preprocessor = NSLKDDPreprocessor()
        preprocessor.load_preprocessor('saved_models')
        
        # Load metrics
        deep_metrics = None
        denoising_metrics = None
        if os.path.exists('results/deep_autoencoder_metrics.json'):
            with open('results/deep_autoencoder_metrics.json', 'r') as f:
                deep_metrics = json.load(f)
        if os.path.exists('results/denoising_autoencoder_metrics.json'):
            with open('results/denoising_autoencoder_metrics.json', 'r') as f:
                denoising_metrics = json.load(f)
        
        return {
            'deep_model': deep_model,
            'deep_threshold': deep_threshold,
            'denoising_model': denoising_model,
            'denoising_threshold': denoising_threshold,
            'preprocessor': preprocessor,
            'deep_metrics': deep_metrics,
            'denoising_metrics': denoising_metrics
        }
    except Exception as e:
        return None


def predict_intrusion(model, X, threshold_info):
    """Predict intrusions."""
    reconstructions = model.predict(X, verbose=0)
    mse = np.mean(np.power(X - reconstructions, 2), axis=1)
    predictions = (mse > threshold_info['threshold']).astype(int)
    return predictions, mse


def main():
    st.title("🛡️ NSL-KDD Network Intrusion Detection System")
    st.markdown("**Deep Learning Autoencoder-Based Anomaly Detection**")
    st.markdown("---")
    
    # Load data
    data = load_everything()
    
    if data is None:
        st.error("❌ Failed to load models. Please run: python train.py --model both --epochs 50")
        st.stop()
    
    # Sidebar
    st.sidebar.title("Configuration")
    model_choice = st.sidebar.radio("Select Model:", ["Deep Autoencoder", "Denoising Autoencoder"])
    
    if model_choice == "Deep Autoencoder":
        model = data['deep_model']
        threshold_info = data['deep_threshold']
        metrics = data['deep_metrics']
        model_name = "deep_autoencoder"
    else:
        model = data['denoising_model']
        threshold_info = data['denoising_threshold']
        metrics = data['denoising_metrics']
        model_name = "denoising_autoencoder"
    
    st.sidebar.success(f"✅ {model_choice} Loaded")
    st.sidebar.metric("Threshold", f"{threshold_info['threshold']:.6f}")
    
    if metrics:
        st.sidebar.metric("Accuracy", f"{metrics.get('accuracy', 0)*100:.2f}%")
        st.sidebar.metric("Precision", f"{metrics.get('precision', 0)*100:.2f}%")
    
    # Tabs
    tab1, tab2, tab3 = st.tabs(["📊 Performance", "🔍 Test Dataset", "📁 Upload Data"])
    
    # Tab 1: Performance
    with tab1:
        st.header("Model Performance Metrics")
        
        if metrics:
            col1, col2, col3, col4, col5 = st.columns(5)
            col1.metric("Accuracy", f"{metrics.get('accuracy', 0):.4f}")
            col2.metric("Precision", f"{metrics.get('precision', 0):.4f}")
            col3.metric("Recall", f"{metrics.get('recall', 0):.4f}")
            col4.metric("F1-Score", f"{metrics.get('f1_score', 0):.4f}")
            col5.metric("ROC-AUC", f"{metrics.get('auc', metrics.get('roc_auc', 0)):.4f}")
            
            st.markdown("---")
            col1, col2 = st.columns(2)
            
            with col1:
                cm_path = f'results/{model_name}_confusion_matrix.png'
                if os.path.exists(cm_path):
                    st.image(cm_path, use_column_width=True)
            
            with col2:
                roc_path = f'results/{model_name}_roc_curve.png'
                if os.path.exists(roc_path):
                    st.image(roc_path, use_column_width=True)
            
            col1, col2 = st.columns(2)
            with col1:
                pr_path = f'results/{model_name}_precision_recall_curve.png'
                if os.path.exists(pr_path):
                    st.image(pr_path, use_column_width=True)
            
            with col2:
                error_path = f'results/{model_name}_error_distribution.png'
                if os.path.exists(error_path):
                    st.image(error_path, use_column_width=True)
        else:
            st.warning("⚠️ Run: python evaluate.py --model both")
    
    # Tab 2: Test on actual dataset
    with tab2:
        st.header("Test on NSL-KDD Dataset")
        st.info("Upload your kdd_test.csv file to test the model")
        
        test_file = st.file_uploader("Upload kdd_test.csv", type=['csv'], key='test')
        
        if test_file:
            # Read the CSV file
            df = pd.read_csv(test_file, header=None, low_memory=False)
            
            # Check if first row is header by seeing if first cell is a string
            if isinstance(df.iloc[0, 0], str) and not df.iloc[0, 0].replace('.', '').replace('-', '').isdigit():
                # First row is header, drop it
                df = df.iloc[1:].reset_index(drop=True)
                # Convert all columns to numeric where possible
                for col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
            
            st.success(f"✅ Loaded {len(df)} samples")
            
            num_samples = st.slider("Samples to test:", 100, min(5000, len(df)), 1000, 100)
            
            if st.button("🚀 Run Detection", type="primary"):
                with st.spinner("Detecting intrusions..."):
                    preprocessor = data['preprocessor']
                    df_subset = df.head(num_samples).copy()
                    
                    # Extract labels if present
                    if df_subset.shape[1] >= 42:
                        y_true = df_subset.iloc[:, 41].values
                        y_true = pd.Series(y_true).apply(lambda x: 0 if x == 'normal' else 1).values
                        df_subset = df_subset.iloc[:, :41]
                    else:
                        y_true = None
                    
                    # Set column names
                    df_subset.columns = preprocessor.column_names[:41]
                    
                    # Encode
                    df_encoded = pd.get_dummies(df_subset, columns=preprocessor.categorical_columns)
                    for col in preprocessor.feature_columns:
                        if col not in df_encoded.columns:
                            df_encoded[col] = 0
                    df_encoded = df_encoded[preprocessor.feature_columns]
                    
                    # Normalize
                    X = preprocessor.scaler.transform(df_encoded)
                    
                    # Predict
                    predictions, errors = predict_intrusion(model, X, threshold_info)
                    
                    st.success("✅ Detection Complete!")
                    
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Total Samples", len(predictions))
                    col2.metric("Normal Traffic", np.sum(predictions == 0))
                    col3.metric("Detected Attacks", np.sum(predictions == 1))
                    
                    if y_true is not None:
                        accuracy = np.mean(predictions == y_true)
                        st.metric("Accuracy", f"{accuracy*100:.2f}%")
                        
                        # Plot
                        fig, ax = plt.subplots(figsize=(10, 5))
                        normal_errors = errors[y_true == 0]
                        attack_errors = errors[y_true == 1]
                        
                        ax.hist(normal_errors, bins=50, alpha=0.6, label='Normal', color='green')
                        ax.hist(attack_errors, bins=50, alpha=0.6, label='Attack', color='red')
                        ax.axvline(threshold_info['threshold'], color='black', linestyle='--', 
                                  linewidth=2, label=f"Threshold")
                        ax.set_xlabel('Reconstruction Error')
                        ax.set_ylabel('Frequency')
                        ax.legend()
                        ax.grid(True, alpha=0.3)
                        st.pyplot(fig)
                    else:
                        # Plot without labels
                        fig, ax = plt.subplots(figsize=(10, 5))
                        ax.hist(errors, bins=50, alpha=0.7, color='steelblue')
                        ax.axvline(threshold_info['threshold'], color='red', linestyle='--', linewidth=2)
                        ax.set_xlabel('Reconstruction Error')
                        ax.set_ylabel('Frequency')
                        ax.grid(True, alpha=0.3)
                        st.pyplot(fig)
                    
                    # Results
                    results_df = pd.DataFrame({
                        'Sample': range(1, len(predictions) + 1),
                        'Prediction': ['Normal' if p == 0 else 'Attack' for p in predictions],
                        'Error': errors
                    })
                    if y_true is not None:
                        results_df['True Label'] = ['Normal' if y == 0 else 'Attack' for y in y_true]
                        results_df['Correct'] = ['✓' if predictions[i] == y_true[i] else '✗' 
                                                for i in range(len(predictions))]
                    
                    st.dataframe(results_df.head(100), use_container_width=True)
                    
                    csv = results_df.to_csv(index=False)
                    st.download_button("📥 Download Results", csv, "results.csv", "text/csv")
    
    # Tab 3: Custom upload
    with tab3:
        st.header("Upload Custom NSL-KDD Data")
        
        uploaded = st.file_uploader("Upload CSV file (NSL-KDD format)", type=['csv'], key='custom')
        
        if uploaded:
            df = pd.read_csv(uploaded, header=None, low_memory=False)
            
            # Check if first row is header
            if isinstance(df.iloc[0, 0], str) and not df.iloc[0, 0].replace('.', '').replace('-', '').isdigit():
                df = df.iloc[1:].reset_index(drop=True)
                for col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
            
            st.success(f"✅ Loaded {len(df)} samples")
            
            with st.expander("Preview"):
                st.dataframe(df.head(20))
            
            if st.button("🔍 Analyze"):
                with st.spinner("Processing..."):
                    preprocessor = data['preprocessor']
                    
                    # Handle labels
                    if df.shape[1] >= 42:
                        y_true = df.iloc[:, 41].values
                        y_true = pd.Series(y_true).apply(lambda x: 0 if x == 'normal' else 1).values
                        df = df.iloc[:, :41]
                        has_labels = True
                    else:
                        y_true = None
                        has_labels = False
                    
                    df.columns = preprocessor.column_names[:41]
                    
                    # Process
                    df_encoded = pd.get_dummies(df, columns=preprocessor.categorical_columns)
                    for col in preprocessor.feature_columns:
                        if col not in df_encoded.columns:
                            df_encoded[col] = 0
                    df_encoded = df_encoded[preprocessor.feature_columns]
                    X = preprocessor.scaler.transform(df_encoded)
                    
                    # Predict
                    predictions, errors = predict_intrusion(model, X, threshold_info)
                    
                    st.success("✅ Complete!")
                    
                    col1, col2 = st.columns(2)
                    col1.metric("Total", len(predictions))
                    col2.metric("Attacks", np.sum(predictions == 1))
                    
                    if has_labels:
                        st.metric("Accuracy", f"{np.mean(predictions == y_true)*100:.2f}%")
                    
                    # Plot
                    fig, ax = plt.subplots(figsize=(10, 5))
                    ax.hist(errors, bins=50, alpha=0.7, color='steelblue')
                    ax.axvline(threshold_info['threshold'], color='red', linestyle='--', linewidth=2)
                    ax.set_xlabel('Reconstruction Error')
                    ax.set_ylabel('Frequency')
                    ax.grid(True, alpha=0.3)
                    st.pyplot(fig)
                    
                    # Download
                    results_df = pd.DataFrame({
                        'Prediction': ['Normal' if p == 0 else 'Attack' for p in predictions],
                        'Error': errors
                    })
                    csv = results_df.to_csv(index=False)
                    st.download_button("📥 Download", csv, "results.csv", "text/csv")


if __name__ == "__main__":
    main()
