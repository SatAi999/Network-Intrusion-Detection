# Complete Usage Guide

Network Intrusion Detection System - Detailed Instructions

## Table of Contents

1. [System Requirements](#system-requirements)
2. [Installation](#installation)
3. [Testing Your Setup](#testing-your-setup)
4. [Understanding the Workflow](#understanding-the-workflow)
5. [Running the Pipeline](#running-the-pipeline)
6. [Interpreting Results](#interpreting-results)
7. [Using the Dashboard](#using-the-dashboard)
8. [Advanced Usage](#advanced-usage)
9. [Troubleshooting](#troubleshooting)
10. [Best Practices](#best-practices)

## System Requirements

### Hardware
- **CPU**: Multi-core processor (Intel i5/AMD Ryzen 5 or better)
- **RAM**: 8 GB minimum, 16 GB recommended
- **Storage**: 2 GB free space
- **GPU** (Optional): NVIDIA GPU with CUDA support for faster training

### Software
- **OS**: Windows 10/11, macOS, or Linux
- **Python**: 3.8, 3.9, 3.10, or 3.11
- **pip**: Latest version recommended

---

## Installation

### Step 1: Install Python Dependencies

```bash
# Create virtual environment (recommended)
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

# Install requirements
pip install -r requirements.txt
```

### Step 2: Verify Installation

```bash
python test_installation.py
```

This will check:
- Python version compatibility
- All required packages
- Dataset availability
- Project module integrity
- TensorFlow functionality

---

## Testing Your Setup

Run the installation test:

```bash
python test_installation.py
```

**Expected Output:**
```
==================================================
🔒 NETWORK INTRUSION DETECTION SYSTEM
   Installation & System Check
==================================================

CHECKING PYTHON VERSION
Python 3.10.x
✅ Python version is compatible (3.8+)

CHECKING DEPENDENCIES
✅ TensorFlow
✅ NumPy
✅ Pandas
... (all dependencies)

CHECKING DATASET
✅ Training data: data/kdd_train.csv (18.23 MB)
✅ Test data: data/kdd_test.csv (7.89 MB)

... (more checks)

🎉 ALL CHECKS PASSED!
```

---

## Understanding the Workflow

The complete pipeline consists of 4 stages:

```
1. PREPROCESSING → 2. TRAINING → 3. EVALUATION → 4. DEPLOYMENT
```

### Stage 1: Data Preprocessing
- Load NSL-KDD dataset
- One-hot encode categorical features
- Normalize numerical features
- Separate normal/attack traffic
- Save preprocessor artifacts

### Stage 2: Model Training
- Build autoencoder architecture
- Train on normal traffic only
- Apply early stopping & learning rate scheduling
- Save trained models
- Generate training plots

### Stage 3: Model Evaluation
- Load trained models
- Compute predictions on test data
- Calculate performance metrics
- Generate visualizations
- Save evaluation reports

### Stage 4: Deployment
- Load trained model in Streamlit app
- Provide interactive interface
- Enable real-time predictions
- Support batch processing

---

## Running the Pipeline

### Option A: Automated Pipeline (Recommended for Beginners)

```bash
# Run everything automatically
python run.py --mode full --epochs 100

# This will:
# 1. Preprocess data
# 2. Train both models
# 3. Evaluate models
# 4. Ask if you want to launch dashboard
```

**Parameters:**
- `--mode`: `full`, `train`, `eval`, or `dashboard`
- `--model`: `deep`, `denoising`, or `both`
- `--epochs`: Number of training epochs (default: 100)
- `--batch_size`: Batch size (default: 256)

### Option B: Manual Step-by-Step

#### Step 1: Preprocessing (Optional - Auto-runs)
```bash
python preprocessing.py
```

**Output:**
- `saved_models/scaler.pkl`
- `saved_models/feature_columns.pkl`
- Console statistics

#### Step 2: Train Models
```bash
# Train both models (recommended)
python train.py --model both --epochs 100 --batch_size 256

# Or train individually
python train.py --model deep --epochs 100
python train.py --model denoising --epochs 100 --noise_factor 0.1
```

**Output Files:**
```
saved_models/
├── deep_autoencoder.h5              # Trained model
├── deep_autoencoder_best.h5         # Best checkpoint
├── deep_autoencoder_threshold.pkl   # Anomaly threshold
├── denoising_autoencoder.h5
├── denoising_autoencoder_best.h5
└── denoising_autoencoder_threshold.pkl

results/
├── deep_autoencoder_training_history.png
├── deep_autoencoder_architecture.png
├── denoising_autoencoder_training_history.png
└── denoising_autoencoder_architecture.png
```

**Training Time:**
- CPU: 15-30 minutes (100 epochs)
- GPU: 5-10 minutes (100 epochs)

#### Step 3: Evaluate Models
```bash
python evaluate.py --model both
```

**Output Files:**
```
results/
├── deep_autoencoder_confusion_matrix.png
├── deep_autoencoder_roc_curve.png
├── deep_autoencoder_precision_recall_curve.png
├── deep_autoencoder_error_distribution.png
├── deep_autoencoder_metrics.json
├── denoising_autoencoder_*.png (same set)
├── denoising_autoencoder_metrics.json
├── model_comparison.csv
├── model_comparison.png
└── evaluation_report.txt
```

#### Step 4: Launch Dashboard
```bash
streamlit run app.py
```

**Dashboard opens at:** http://localhost:8501

---

## Interpreting Results

### Training History Plot

**What to Look For:**
- **Decreasing Loss**: Both training and validation loss should decrease
- **Convergence**: Loss should plateau (flatten out)
- **No Overfitting**: Validation loss shouldn't increase while training loss decreases

**Good Example:**
```
Training Loss:   ▼▼▼▼▼___  (decreases then plateaus)
Validation Loss: ▼▼▼▼▼___  (follows training loss)
```

**Bad Example (Overfitting):**
```
Training Loss:   ▼▼▼▼▼▼▼▼  (keeps decreasing)
Validation Loss: ▼▼▲▲▲▲▲▲  (starts increasing)
```

### Performance Metrics

#### Accuracy
- **Definition**: Percentage of correct predictions
- **Good Score**: > 85%
- **Interpretation**: Overall correctness

#### Precision
- **Definition**: Of all predicted attacks, how many were actual attacks?
- **Good Score**: > 85%
- **High Precision = Low False Alarms**

#### Recall (Detection Rate)
- **Definition**: Of all actual attacks, how many did we detect?
- **Good Score**: > 80%
- **High Recall = Few Missed Attacks**

#### F1-Score
- **Definition**: Harmonic mean of Precision and Recall
- **Good Score**: > 85%
- **Interpretation**: Balance between Precision and Recall

#### ROC-AUC
- **Definition**: Area Under ROC Curve
- **Perfect Score**: 1.0
- **Good Score**: > 0.90
- **Random Classifier**: 0.5

### Confusion Matrix

```
                Predicted
              Normal  Attack
Actual Normal   TN      FP      ← False Positives (False Alarms)
       Attack   FN      TP      ← False Negatives (Missed Attacks)
                ↑       ↑
         Missed Normal  Detected Attacks
```

**Ideal Result:**
- High TN (True Negatives): Correctly identified normal traffic
- High TP (True Positives): Correctly detected attacks
- Low FP (False Positives): Few false alarms
- Low FN (False Negatives): Few missed attacks

### ROC Curve

**How to Read:**
- Curve closer to top-left = Better performance
- Diagonal line = Random classifier
- Area under curve (AUC) = Overall performance

**Zones:**
- **Excellent**: AUC > 0.95
- **Very Good**: AUC 0.90-0.95
- **Good**: AUC 0.85-0.90
- **Fair**: AUC 0.80-0.85
- **Poor**: AUC < 0.80

### Error Distribution

**What to Look For:**
- **Two Distinct Peaks**: Normal (left), Attack (right)
- **Clear Separation**: Minimal overlap between distributions
- **Threshold Position**: Should be between the two peaks

**Interpretation:**
- More separation = Better detection
- Overlap region = Difficult cases
- Threshold determines trade-off between FP and FN

---

## Using the Dashboard

### Launching the Dashboard

```bash
streamlit run app.py
```

The dashboard opens in your browser at: http://localhost:8501

### Dashboard Features

#### 1. Model Selection
- Choose between Deep Autoencoder or Denoising Autoencoder
- View model threshold information

#### 2. Single Prediction Tab
- Input individual traffic features
- Get instant prediction (Normal/Attack)
- View reconstruction error

#### 3. Batch Detection Tab
- **Upload CSV File**: NSL-KDD format
- **Run Detection**: Batch prediction on all samples
- **View Results**: 
  - Summary statistics
  - Error distribution plot
  - Detailed results table
- **Download Results**: Export predictions to CSV

#### 4. Model Performance Tab
- View evaluation metrics
- See confusion matrix
- Examine ROC curve
- Analyze error distributions
- Review training history

### Sample Workflow in Dashboard

1. **Select Model**: Choose "Deep Autoencoder"
2. **Navigate to**: "Batch Detection" tab
3. **Upload File**: `data/kdd_test.csv` (or subset)
4. **Click**: "Run Detection" button
5. **Review Results**:
   - Total samples analyzed
   - Normal vs Attack count
   - Error distribution visualization
6. **Download**: Click "Download Results (CSV)"

---

## Advanced Usage

### Custom Training Configuration

Edit `config.py` for advanced customization:

```python
MODEL_CONFIG = {
    'deep_autoencoder': {
        'encoding_dims': [128, 64, 32, 16],  # Deeper network
        'dropout_rate': 0.3,                  # More regularization
        ...
    }
}

TRAINING_CONFIG = {
    'learning_rate': 0.0005,  # Lower learning rate
    'batch_size': 512,         # Larger batches
    ...
}
```

### Transfer Learning

Train on your own network data:

1. Format your data to match NSL-KDD structure
2. Replace `data/kdd_train.csv` with your data
3. Run preprocessing to adjust to new features
4. Train model on your data

### Hyperparameter Tuning

Test different configurations:

```bash
# Test different architectures
python train.py --epochs 50  # Quick test

# Test threshold sensitivity
python train.py --threshold_k 2.0  # More sensitive
python train.py --threshold_k 4.0  # Less sensitive

# Test noise levels (denoising)
python train.py --model denoising --noise_factor 0.05  # Less noise
python train.py --model denoising --noise_factor 0.15  # More noise
```

### Batch Prediction Script

Create custom batch prediction:

```python
from tensorflow import keras
from preprocessing import NSLKDDPreprocessor
from autoencoder_model import AnomalyDetector
import pickle

# Load model
model = keras.models.load_model('saved_models/deep_autoencoder.h5')

# Load threshold
with open('saved_models/deep_autoencoder_threshold.pkl', 'rb') as f:
    threshold_info = pickle.load(f)

detector = AnomalyDetector(model)
detector.threshold = threshold_info['threshold']

# Load and preprocess your data
preprocessor = NSLKDDPreprocessor()
preprocessor.load_preprocessor('saved_models')
# ... preprocess your data ...

# Predict
predictions, errors = detector.predict(your_data)
```

---

## Troubleshooting

### Issue 1: Import Errors

**Error:**
```
ModuleNotFoundError: No module named 'tensorflow'
```

**Solution:**
```bash
pip install -r requirements.txt
```

### Issue 2: Out of Memory

**Error:**
```
ResourceExhaustedError: OOM when allocating tensor
```

**Solution:**
```bash
# Reduce batch size
python train.py --batch_size 128

# Or even smaller
python train.py --batch_size 64
```

### Issue 3: Slow Training

**Problem**: Training takes too long

**Solutions:**
1. Reduce epochs: `--epochs 50`
2. Reduce batch size: `--batch_size 128`
3. Use GPU if available
4. Use smaller architecture (edit `config.py`)

### Issue 4: Low Performance

**Problem**: Model accuracy < 80%

**Solutions:**
1. Train longer: `--epochs 150`
2. Adjust threshold: `--threshold_k 2.5`
3. Try different architecture
4. Check data quality
5. Ensure using correct labels

### Issue 5: Dashboard Won't Start

**Error:**
```
FileNotFoundError: saved_models/deep_autoencoder.h5
```

**Solution:**
```bash
# Train models first
python train.py --model both
# Then launch dashboard
streamlit run app.py
```

### Issue 6: High False Positive Rate

**Problem**: Too many normal samples flagged as attacks

**Solution:**
```bash
# Increase threshold (less sensitive)
python train.py --threshold_k 3.5
```

### Issue 7: High False Negative Rate

**Problem**: Missing too many attacks

**Solution:**
```bash
# Decrease threshold (more sensitive)
python train.py --threshold_k 2.5
```

---

## Best Practices

### 1. Always Use Virtual Environment

```bash
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
```

### 2. Test Before Production Training

```bash
# Quick test first (10 epochs)
python train.py --model deep --epochs 10

# If successful, full training
python train.py --model both --epochs 100
```

### 3. Save Experiments

Organize different experiments:

```bash
# Create experiment directories
mkdir experiments/exp1
cp saved_models/* experiments/exp1/
cp results/* experiments/exp1/
```

### 4. Monitor Training

Watch for:
- Decreasing loss
- Stable validation loss
- No extreme overfitting

### 5. Validate Thoroughly

Always run evaluation:

```bash
python evaluate.py --model both
```

Review all metrics before deployment.

### 6. Regular Retraining

- Retrain periodically with new normal traffic
- Update baseline as network patterns evolve
- Monitor drift in reconstruction errors

### 7. Tune for Your Use Case

- **Security-critical**: Lower threshold (more sensitive)
- **High-traffic networks**: Higher threshold (fewer false positives)
- **Research**: Use default settings first

---

## Performance Optimization

### CPU Optimization

```python
# In train.py or config.py, add:
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(4)
tf.config.threading.set_inter_op_parallelism_threads(4)
```

### GPU Optimization

```python
# Enable mixed precision training
from tensorflow.keras import mixed_precision
mixed_precision.set_global_policy('mixed_float16')
```

### Memory Optimization

```python
# Enable memory growth
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
```

---

## Maintenance

### Regular Tasks

1. **Weekly**: Check model performance on new data
2. **Monthly**: Retrain with updated normal traffic
3. **Quarterly**: Review and update architecture
4. **Annually**: Full system audit and upgrade

### Backup Important Files

```bash
# Backup trained models
cp -r saved_models/ backup/saved_models_$(date +%Y%m%d)/

# Backup results
cp -r results/ backup/results_$(date +%Y%m%d)/
```

---

## Getting Help

1. **Check Documentation**:
   - README.md (comprehensive)
   - QUICKSTART.md (quick reference)
   - This file (detailed guide)

2. **Run Tests**:
   ```bash
   python test_installation.py
   ```

3. **Review Logs**:
   - Training output
   - Error messages
   - Evaluation reports

4. **Community**:
   - GitHub Issues
   - Documentation examples
   - Code comments

---

**You're now ready to use the Network Intrusion Detection System like a pro!** 🚀

For more information, see:
- [README.md](README.md) - Comprehensive project documentation
- [QUICKSTART.md](QUICKSTART.md) - Quick getting started guide
- [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) - Project overview
