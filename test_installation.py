"""
Installation Test & System Check
=================================
Run this script to verify your environment is ready.
"""

import sys
import os


def print_header(text):
    """Print formatted header."""
    print("\n" + "="*60)
    print(text)
    print("="*60)


def check_python_version():
    """Check Python version."""
    print_header("CHECKING PYTHON VERSION")
    version = sys.version_info
    print(f"Python {version.major}.{version.minor}.{version.micro}")
    
    if version.major >= 3 and version.minor >= 8:
        print("✅ Python version is compatible (3.8+)")
        return True
    else:
        print("❌ Python 3.8+ required")
        return False


def check_dependencies():
    """Check if required packages are installed."""
    print_header("CHECKING DEPENDENCIES")
    
    required_packages = {
        'tensorflow': 'TensorFlow',
        'numpy': 'NumPy',
        'pandas': 'Pandas',
        'sklearn': 'Scikit-learn',
        'matplotlib': 'Matplotlib',
        'seaborn': 'Seaborn',
        'streamlit': 'Streamlit'
    }
    
    missing = []
    installed = []
    
    for package, name in required_packages.items():
        try:
            __import__(package)
            print(f"✅ {name}")
            installed.append(name)
        except ImportError:
            print(f"❌ {name} - Not installed")
            missing.append(name)
    
    if missing:
        print(f"\n⚠️  Missing packages: {', '.join(missing)}")
        print("\nInstall with: pip install -r requirements.txt")
        return False
    else:
        print("\n✅ All dependencies installed!")
        return True


def check_dataset():
    """Check if dataset files exist."""
    print_header("CHECKING DATASET")
    
    files = {
        'data/kdd_train.csv': 'Training data',
        'data/kdd_test.csv': 'Test data'
    }
    
    all_found = True
    for filepath, description in files.items():
        if os.path.exists(filepath):
            size = os.path.getsize(filepath) / (1024 * 1024)  # MB
            print(f"✅ {description}: {filepath} ({size:.2f} MB)")
        else:
            print(f"❌ {description}: {filepath} - Not found")
            all_found = False
    
    if not all_found:
        print("\n⚠️  Please download NSL-KDD dataset and place in data/ directory")
    
    return all_found


def check_directories():
    """Check if required directories exist."""
    print_header("CHECKING DIRECTORIES")
    
    directories = ['data', 'saved_models', 'results']
    
    for directory in directories:
        if os.path.exists(directory):
            print(f"✅ {directory}/")
        else:
            print(f"⚠️  {directory}/ - Creating...")
            os.makedirs(directory, exist_ok=True)
            print(f"   Created {directory}/")
    
    return True


def check_modules():
    """Check if project modules can be imported."""
    print_header("CHECKING PROJECT MODULES")
    
    modules = [
        'preprocessing',
        'autoencoder_model',
        'train',
        'evaluate',
        'utils',
        'config'
    ]
    
    all_ok = True
    for module in modules:
        try:
            __import__(module)
            print(f"✅ {module}.py")
        except Exception as e:
            print(f"❌ {module}.py - Error: {e}")
            all_ok = False
    
    return all_ok


def test_tensorflow():
    """Test TensorFlow installation."""
    print_header("TESTING TENSORFLOW")
    
    try:
        import tensorflow as tf
        print(f"TensorFlow version: {tf.__version__}")
        
        # Check GPU availability
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            print(f"✅ GPU available: {len(gpus)} device(s)")
            for i, gpu in enumerate(gpus):
                print(f"   GPU {i}: {gpu}")
        else:
            print("ℹ️  No GPU detected (CPU will be used)")
        
        # Simple test
        x = tf.constant([[1.0, 2.0], [3.0, 4.0]])
        print("✅ TensorFlow is working correctly")
        return True
    except Exception as e:
        print(f"❌ TensorFlow error: {e}")
        return False


def display_next_steps():
    """Display next steps."""
    print_header("NEXT STEPS")
    
    print("""
✨ Your environment is ready! Here's what to do next:

1️⃣  Quick Test (10 epochs, fast)
   python train.py --model deep --epochs 10

2️⃣  Full Training (recommended)
   python run.py --mode full --epochs 100

3️⃣  Dashboard Only (if models already trained)
   streamlit run app.py

4️⃣  Read Documentation
   - README.md (comprehensive guide)
   - QUICKSTART.md (step-by-step instructions)
   - PROJECT_SUMMARY.md (project overview)

📚 For help: python run.py --help
    """)


def main():
    """Main test function."""
    print("\n" + "="*60)
    print("🔒 NETWORK INTRUSION DETECTION SYSTEM")
    print("   Installation & System Check")
    print("="*60)
    
    results = {
        'Python Version': check_python_version(),
        'Dependencies': check_dependencies(),
        'Dataset': check_dataset(),
        'Directories': check_directories(),
        'Project Modules': check_modules(),
        'TensorFlow': test_tensorflow()
    }
    
    print_header("SUMMARY")
    
    for check, status in results.items():
        symbol = "✅" if status else "❌"
        print(f"{symbol} {check}")
    
    all_passed = all(results.values())
    
    if all_passed:
        print("\n🎉 ALL CHECKS PASSED!")
        display_next_steps()
    else:
        print("\n⚠️  SOME CHECKS FAILED")
        print("\nPlease fix the issues above before proceeding.")
        print("Common fixes:")
        print("  - Install missing packages: pip install -r requirements.txt")
        print("  - Download NSL-KDD dataset to data/ directory")
    
    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
