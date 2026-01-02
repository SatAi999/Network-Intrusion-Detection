# Quick Start Guide

## Getting Started in 3 Steps

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Prepare Dataset
Place your NSL-KDD dataset files in the `data/` folder:
- `data/kdd_train.csv`
- `data/kdd_test.csv`

### Step 3: Run the Pipeline

#### Option A: Automated (Recommended)
```bash
# Run complete pipeline (train + evaluate + dashboard)
python run.py --mode full

# Train only
python run.py --mode train --epochs 100

# Evaluate only
python run.py --mode eval

# Dashboard only
python run.py --mode dashboard
```

#### Option B: Manual Steps
```bash
# 1. Train models
python train.py --model both --epochs 100

# 2. Evaluate models
python evaluate.py --model both

# 3. Launch dashboard
streamlit run app.py
```

## Expected Output

### After Training:
- `saved_models/deep_autoencoder.h5`
- `saved_models/denoising_autoencoder.h5`
- Training history plots in `results/`

### After Evaluation:
- Performance metrics (Accuracy, Precision, Recall, F1-Score)
- Confusion matrices
- ROC curves
- Error distribution plots

### Dashboard Features:
- Upload CSV files for batch detection
- Real-time intrusion analysis
- Interactive visualizations
- Download detection results

---

## 🎯 Command Line Arguments

### train.py
```bash
python train.py [OPTIONS]

Options:
  --model {deep,denoising,both}  Model to train (default: both)
  --epochs INT                   Training epochs (default: 100)
  --batch_size INT               Batch size (default: 256)
  --learning_rate FLOAT          Learning rate (default: 0.001)
  --noise_factor FLOAT           Noise for denoising (default: 0.1)
  --threshold_k FLOAT            Threshold multiplier (default: 3.0)
```

### evaluate.py
```bash
python evaluate.py [OPTIONS]

Options:
  --model {deep,denoising,both}  Model to evaluate (default: both)
```

### run.py
```bash
python run.py [OPTIONS]

Options:
  --mode {full,train,eval,dashboard}  Execution mode (default: full)
  --model {deep,denoising,both}       Model selection (default: both)
  --epochs INT                        Training epochs (default: 100)
  --batch_size INT                    Batch size (default: 256)
```

---

## 🔧 Troubleshooting

### Issue: ModuleNotFoundError
**Solution:** Install dependencies
```bash
pip install -r requirements.txt
```

### Issue: Dataset not found
**Solution:** Ensure files are in correct location
```
data/
  ├── kdd_train.csv
  └── kdd_test.csv
```

### Issue: Out of memory during training
**Solution:** Reduce batch size
```bash
python train.py --batch_size 128
```

### Issue: Dashboard not loading
**Solution:** Check if models are trained
```bash
# Train models first
python train.py --model both
# Then launch dashboard
streamlit run app.py
```

---

## 📈 Performance Tips

1. **GPU Acceleration**: Install TensorFlow-GPU for faster training
2. **Hyperparameter Tuning**: Experiment with different encoding dimensions
3. **Data Augmentation**: Add more noise variations for denoising autoencoder
4. **Ensemble Methods**: Combine predictions from multiple models

---

## 📞 Support

For issues or questions:
1. Check the main [README.md](README.md)
2. Review code documentation
3. Open an issue on GitHub

---

## ⏱️ Estimated Runtime

- **Preprocessing**: 1-2 minutes
- **Training (100 epochs)**: 15-30 minutes (CPU) / 5-10 minutes (GPU)
- **Evaluation**: 2-5 minutes
- **Total**: ~20-40 minutes for complete pipeline

---

Happy detecting! 🔒
