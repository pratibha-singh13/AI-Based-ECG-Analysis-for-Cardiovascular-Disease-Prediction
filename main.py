"""
ECG Classification Project - Main Runner Script
Author: AI Assistant  
Date: October 2025
"""

import os
import sys
import argparse
from datetime import datetime

def print_banner():
    """Print project banner"""
    print("=" * 70)
    print("🫀 ECG CARDIOVASCULAR DISEASE PREDICTION USING CNN")
    print("=" * 70)
    print("📅 Date:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    print("🤖 AI-Powered ECG Analysis with Medical Recommendations")
    print("=" * 70)

def check_requirements():
    """Check if all required packages are installed"""
    print("\n🔍 Checking requirements...")
    
    required_packages = [
        'tensorflow', 'keras', 'numpy', 'pandas', 'matplotlib', 
        'seaborn', 'sklearn', 'cv2', 'PIL', 'gradio', 'requests'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            if package == 'cv2':
                import cv2
            elif package == 'PIL':
                from PIL import Image
            elif package == 'sklearn':
                import sklearn
            else:
                __import__(package)
            print(f"✅ {package}")
        except ImportError:
            print(f"❌ {package}")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n⚠️ Missing packages: {', '.join(missing_packages)}")
        print("Please install them using: pip install -r requirements.txt")
        return False
    else:
        print("✅ All requirements satisfied!")
        return True

def run_data_exploration():
    """Run data exploration and analysis"""
    print("\n🔍 STEP 1: DATA EXPLORATION")
    print("-" * 40)
    
    try:
        from data_exploration import ECGDataExplorer
        explorer = ECGDataExplorer()
        stats, properties_df = explorer.generate_dataset_report()
        print("✅ Data exploration completed successfully!")
        return True
    except Exception as e:
        print(f"❌ Error in data exploration: {e}")
        return False

def run_model_training():
    """Run CNN model training"""
    print("\n🧠 STEP 2: CNN MODEL TRAINING")
    print("-" * 40)
    
    try:
        from ecg_cnn_model import ECGClassifier
        
        # Initialize classifier
        data_dir = "dataset"
        classifier = ECGClassifier(data_dir)
        
        # Load data
        print("📊 Loading dataset...")
        train_gen, val_gen, test_gen = classifier.load_and_preprocess_data()
        
        # Build model
        print("🏗️ Building CNN model...")
        model = classifier.build_model()
        
        # Train model
        print("🚀 Starting training...")
        history = classifier.train_model(train_gen, val_gen, epochs=30)
        
        # Fine-tune model
        print("⚡ Fine-tuning model...")
        history_fine = classifier.fine_tune_model(train_gen, val_gen, epochs=15)
        
        # Plot training history
        classifier.plot_training_history(history, history_fine)
        
        # Evaluate model
        print("📈 Evaluating model...")
        report, cm = classifier.evaluate_model(test_gen)
        
        # Save model
        classifier.save_model('final_ecg_model.h5')
        
        print("✅ Model training completed successfully!")
        return True, classifier
        
    except Exception as e:
        print(f"❌ Error in model training: {e}")
        return False, None

def run_gradio_app():
    """Launch Gradio application"""
    print("\n🌐 STEP 3: LAUNCHING GRADIO APP")
    print("-" * 40)
    
    try:
        from gradio_app import ECGGradioApp
        
        # Check if model exists
        if not os.path.exists('final_ecg_model.h5'):
            print("❌ Model file not found. Please train the model first.")
            return False
        
        # Create and launch app
        app = ECGGradioApp('final_ecg_model.h5')
        print("🚀 Launching Gradio interface...")
        app.launch(share=True, debug=True)
        
        return True
        
    except Exception as e:
        print(f"❌ Error launching Gradio app: {e}")
        return False

def main():
    """Main function with command line arguments"""
    parser = argparse.ArgumentParser(description='ECG Classification Project')
    parser.add_argument('--step', choices=['explore', 'train', 'app', 'all'], 
                       default='all', help='Which step to run')
    parser.add_argument('--skip-check', action='store_true', 
                       help='Skip requirements check')
    
    args = parser.parse_args()
    
    # Print banner
    print_banner()
    
    # Check requirements
    if not args.skip_check:
        if not check_requirements():
            sys.exit(1)
    
    # Run selected steps
    if args.step in ['explore', 'all']:
        if not run_data_exploration():
            print("❌ Data exploration failed!")
            if args.step == 'explore':
                sys.exit(1)
    
    if args.step in ['train', 'all']:
        success, classifier = run_model_training()
        if not success:
            print("❌ Model training failed!")
            if args.step == 'train':
                sys.exit(1)
    
    if args.step in ['app', 'all']:
        if not run_gradio_app():
            print("❌ Gradio app launch failed!")
            if args.step == 'app':
                sys.exit(1)
    
    print("\n🎉 PROJECT COMPLETED SUCCESSFULLY!")
    print("=" * 70)

def quick_start():
    """Quick start function for immediate execution"""
    print_banner()
    
    print("🚀 QUICK START MODE")
    print("Running all steps automatically...")
    
    # Check requirements
    if not check_requirements():
        print("Please install requirements first: pip install -r requirements.txt")
        return
    
    # Run all steps
    print("\n1️⃣ Running data exploration...")
    if run_data_exploration():
        print("✅ Data exploration completed!")
    
    print("\n2️⃣ Training CNN model...")
    success, classifier = run_model_training()
    if success:
        print("✅ Model training completed!")
        
        print("\n3️⃣ Launching Gradio app...")
        run_gradio_app()
    else:
        print("❌ Training failed!")

if __name__ == "__main__":
    if len(sys.argv) == 1:
        # No arguments provided, run quick start
        quick_start()
    else:
        # Arguments provided, run main with arguments
        main()