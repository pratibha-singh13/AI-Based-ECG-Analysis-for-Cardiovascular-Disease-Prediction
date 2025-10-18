# 🫀 ECG Cardiovascular Disease Prediction using CNN

An AI-powered ECG image classification system that predicts cardiovascular conditions and provides medical recommendations using deep learning and NVIDIA API integration.

## 📋 Overview

This project implements a Convolutional Neural Network (CNN) for classifying ECG images into four categories:
- 🔴 **Myocardial Infarction** (Heart Attack)
- 🟡 **Abnormal Heartbeat** (Arrhythmia)
- 🟠 **History of MI** (Previous Heart Attack)
- 🟢 **Normal** (Healthy Heart)

## 🎯 Features

- **Deep Learning CNN Model**: ResNet50-based transfer learning
- **Interactive Web Interface**: Gradio-powered user-friendly interface
- **AI Medical Recommendations**: NVIDIA API integration for personalized advice
- **Comprehensive Analysis**: Detailed confidence scores and visualizations
- **Medical Disclaimers**: Proper medical safety warnings

## 📁 Project Structure

```
├── dataset/
│   ├── train/
│   │   ├── ECG Images of Myocardial Infarction Patients (240x12=2880)/
│   │   ├── ECG Images of Patient that have abnormal heartbeat (233x12=2796)/
│   │   ├── ECG Images of Patient that have History of MI (172x12=2064)/
│   │   └── Normal Person ECG Images (284x12=3408)/
│   └── test/ (same structure as train)
├── ecg_cnn_model.py          # CNN model training script
├── gradio_app.py              # Gradio web interface
├── data_exploration.py        # Dataset analysis and visualization
├── main.py                    # Main runner script
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## 🚀 Quick Start

### Option 1: Run Everything Automatically
```bash
python main.py
```

### Option 2: Step-by-Step Execution
```bash
# 1. Explore dataset
python main.py --step explore

# 2. Train model
python main.py --step train

# 3. Launch Gradio app
python main.py --step app
```

## 🛠️ Installation

### Prerequisites
- Python 3.8+ 
- NVIDIA GPU (recommended for training)
- 8GB+ RAM

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Manual Package Installation
```bash
pip install tensorflow keras numpy pandas matplotlib seaborn scikit-learn opencv-python Pillow gradio requests openai
```

## 📊 Dataset Information

The dataset contains **11,148 ECG images** distributed across 4 classes:

| Class | Train Images | Test Images | Total | Percentage |
|-------|-------------|-------------|-------|------------|
| Myocardial Infarction | 2,880 | 2,880 | 5,760 | 51.7% |
| Abnormal Heartbeat | 2,796 | 2,796 | 5,592 | 50.2% |
| History of MI | 2,064 | 2,064 | 4,128 | 37.0% |
| Normal | 3,408 | 3,408 | 6,816 | 61.1% |

## 🧠 Model Architecture

- **Base Model**: ResNet50 (pre-trained on ImageNet)
- **Input Size**: 224x224x3
- **Transfer Learning**: Feature extraction + fine-tuning
- **Classification Head**: 
  - Global Average Pooling
  - Dense layers with dropout
  - Batch normalization
  - Softmax output (4 classes)

## 🎨 Web Interface Features

### Upload & Analysis
- Drag-and-drop ECG image upload
- Real-time classification
- Confidence scores visualization
- Sample ECG images for testing

### Medical Recommendations
- **NVIDIA API Integration**: AI-powered medical advice
- **Condition-Specific Guidance**: Tailored recommendations
- **Emergency Information**: Critical care instructions
- **Lifestyle Advice**: Diet, exercise, and monitoring tips

## 🔑 NVIDIA API Configuration

The system uses NVIDIA's AI API for medical recommendations:

```python
nvidia_api_key = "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"
```

**Note**: This API key is already configured in the code.

## 📈 Model Performance

The model achieves high accuracy through:
- **Transfer Learning**: Pre-trained ResNet50 features
- **Data Augmentation**: Rotation, shifting, zooming
- **Fine-tuning**: Optimized for ECG patterns
- **Early Stopping**: Prevents overfitting
- **Learning Rate Scheduling**: Adaptive optimization

## 🏥 Medical Recommendations by Condition

### 🟢 Normal ECG
- Heart health maintenance tips
- Preventive exercises
- Healthy diet recommendations
- Routine check-up schedules

### 🔴 Myocardial Infarction
- **EMERGENCY**: Immediate medical attention
- Post-MI medications (informational)
- Cardiac rehabilitation exercises
- Lifestyle modifications

### 🟡 Abnormal Heartbeat
- Arrhythmia explanation
- Safe exercise recommendations
- Heart rhythm diet tips
- Monitoring guidelines

### 🟠 History of MI
- Secondary prevention strategies
- Long-term medication management
- Risk factor control
- Follow-up care importance

## ⚠️ Important Medical Disclaimer

**This tool is for educational purposes only and should not replace professional medical advice, diagnosis, or treatment. Always consult with qualified healthcare providers for medical concerns.**

### Emergency Contacts
- **US Emergency**: 911
- **India Emergency**: 108
- **Other Countries**: Local emergency number

## 📱 Usage Examples

### Training the Model
```python
from ecg_cnn_model import ECGClassifier

classifier = ECGClassifier('dataset')
train_gen, val_gen, test_gen = classifier.load_and_preprocess_data()
model = classifier.build_model()
history = classifier.train_model(train_gen, val_gen)
classifier.save_model('final_ecg_model.h5')
```

### Running Data Exploration
```python
from data_exploration import ECGDataExplorer

explorer = ECGDataExplorer()
stats, properties_df = explorer.generate_dataset_report()
```

### Launching Gradio App
```python
from gradio_app import ECGGradioApp

app = ECGGradioApp('final_ecg_model.h5')
app.launch(share=True)
```

## 🔧 Troubleshooting

### Common Issues

1. **Model not found error**
   ```bash
   # Train the model first
   python main.py --step train
   ```

2. **CUDA/GPU issues**
   ```bash
   # Check TensorFlow GPU support
   python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
   ```

3. **Memory errors**
   - Reduce batch size in `ecg_cnn_model.py`
   - Use CPU instead of GPU for inference

4. **API connection issues**
   - Check internet connection
   - Verify NVIDIA API key
   - Check API rate limits

## 📊 File Outputs

The system generates several output files:
- `final_ecg_model.h5` - Trained CNN model
- `confusion_matrix.png` - Model evaluation
- `training_history.png` - Training curves
- `dataset_distribution.png` - Data analysis
- `sample_images.png` - Dataset samples

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/improvement`)
3. Commit changes (`git commit -am 'Add improvement'`)
4. Push to branch (`git push origin feature/improvement`)
5. Create Pull Request

## 📄 License

This project is for educational purposes. Please ensure proper medical supervision when using in clinical settings.

## 🙏 Acknowledgments

- **Dataset**: ECG Images for cardiovascular disease classification
- **NVIDIA**: AI API for medical recommendations
- **TensorFlow/Keras**: Deep learning framework
- **Gradio**: Web interface framework
- **ResNet50**: Pre-trained model architecture

## 📞 Support

For technical support or questions:
- Create an issue in the repository
- Check the troubleshooting section
- Review the medical disclaimer

---

**Created by**: AI Assistant  
**Date**: October 2025  
**Version**: 1.0.0

🫀 **Remember**: This tool assists healthcare decisions but never replaces professional medical advice. Always consult healthcare providers for medical concerns.