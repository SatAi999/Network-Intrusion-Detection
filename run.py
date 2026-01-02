"""
Quick Start Script - Network Intrusion Detection System
========================================================
This script provides a simple way to run the entire pipeline.
"""

import os
import sys
import argparse


def print_banner():
    """Print project banner."""
    print("\n" + "="*70)
    print("🔒 AUTOENCODER-BASED NETWORK INTRUSION DETECTION SYSTEM")
    print("="*70)
    print("Deep Learning for Cybersecurity | Unsupervised Anomaly Detection\n")


def check_data_files():
    """Check if dataset files exist."""
    train_file = 'data/kdd_train.csv'
    test_file = 'data/kdd_test.csv'
    
    if not os.path.exists(train_file) or not os.path.exists(test_file):
        print("❌ ERROR: Dataset files not found!")
        print(f"\nPlease ensure the following files exist:")
        print(f"  - {train_file}")
        print(f"  - {test_file}")
        print("\nDownload NSL-KDD dataset and place in data/ directory")
        return False
    
    print("✅ Dataset files found")
    return True


def run_training(model='both', epochs=100, batch_size=256):
    """Run training script."""
    print("\n" + "="*70)
    print("STEP 1: TRAINING MODELS")
    print("="*70)
    
    cmd = f"python train.py --model {model} --epochs {epochs} --batch_size {batch_size}"
    print(f"\nExecuting: {cmd}\n")
    
    return os.system(cmd)


def run_evaluation(model='both'):
    """Run evaluation script."""
    print("\n" + "="*70)
    print("STEP 2: EVALUATING MODELS")
    print("="*70)
    
    cmd = f"python evaluate.py --model {model}"
    print(f"\nExecuting: {cmd}\n")
    
    return os.system(cmd)


def launch_dashboard():
    """Launch Streamlit dashboard."""
    print("\n" + "="*70)
    print("STEP 3: LAUNCHING INTERACTIVE DASHBOARD")
    print("="*70)
    
    cmd = "streamlit run app.py"
    print(f"\nExecuting: {cmd}\n")
    print("📊 Dashboard will open in your browser...")
    print("Press Ctrl+C to stop the server\n")
    
    return os.system(cmd)


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description='Quick Start - Network Intrusion Detection System'
    )
    parser.add_argument(
        '--mode',
        type=str,
        default='full',
        choices=['full', 'train', 'eval', 'dashboard'],
        help='Execution mode: full (all steps), train, eval, or dashboard'
    )
    parser.add_argument(
        '--model',
        type=str,
        default='both',
        choices=['deep', 'denoising', 'both'],
        help='Model to use: deep, denoising, or both'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=100,
        help='Number of training epochs'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        default=256,
        help='Batch size for training'
    )
    
    args = parser.parse_args()
    
    print_banner()
    
    # Check data files
    if not check_data_files():
        return
    
    # Execute based on mode
    if args.mode == 'train':
        run_training(args.model, args.epochs, args.batch_size)
    
    elif args.mode == 'eval':
        run_evaluation(args.model)
    
    elif args.mode == 'dashboard':
        launch_dashboard()
    
    elif args.mode == 'full':
        # Run complete pipeline
        print("\n🚀 Running complete pipeline...\n")
        
        # Step 1: Train
        exit_code = run_training(args.model, args.epochs, args.batch_size)
        if exit_code != 0:
            print("\n❌ Training failed!")
            return
        
        # Step 2: Evaluate
        exit_code = run_evaluation(args.model)
        if exit_code != 0:
            print("\n❌ Evaluation failed!")
            return
        
        # Step 3: Ask about dashboard
        print("\n" + "="*70)
        response = input("\n🎯 Launch interactive dashboard? (y/n): ")
        if response.lower() == 'y':
            launch_dashboard()
        else:
            print("\n✅ Pipeline complete! You can launch the dashboard later with:")
            print("   python run.py --mode dashboard")
    
    print("\n" + "="*70)
    print("🎉 DONE!")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()
