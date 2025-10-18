"""
Complete ECG Classification System - Production Ready
Author: AI Assistant
Date: October 2025
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import cv2
from PIL import Image
import gradio as gr
import requests
import json
from datetime import datetime
import glob
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

class ProductionECGSystem:
    def __init__(self, data_dir='dataset'):
        self.data_dir = data_dir
        self.img_height = 224
        self.img_width = 224
        self.batch_size = 16  # Reduced for stability
        self.num_classes = 4
        self.class_names = [
            'Myocardial Infarction',
            'Abnormal Heartbeat',
            'History of MI',
            'Normal'
        ]
        self.model = None
        self.nvidia_api_key = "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"
        self.nvidia_api_url = "https://integrate.api.nvidia.com/v1/chat/completions"
    
    def load_data_manually(self):
        """Load data manually to avoid issues with flow_from_directory"""
        print("📊 Loading ECG data manually...")
        
        X_train, X_val, X_test = [], [], []
        y_train, y_val, y_test = [], [], []
        
        # Map full folder names to class indices
        folder_mapping = {
            'ECG Images of Myocardial Infarction Patients (240x12=2880)': 0,
            'ECG Images of Patient that have abnormal heartbeat (233x12=2796)': 1,
            'ECG Images of Patient that have History of MI (172x12=2064)': 2,
            'Normal Person ECG Images (284x12=3408)': 3
        }
        
        # Load training data
        train_path = os.path.join(self.data_dir, 'train')
        for folder_name, class_idx in folder_mapping.items():
            folder_path = os.path.join(train_path, folder_name)
            if os.path.exists(folder_path):
                image_files = glob.glob(os.path.join(folder_path, '*.jpg'))
                print(f"Found {len(image_files)} images in {self.class_names[class_idx]} (train)")
                
                # Limit number of images per class for demo (to avoid memory issues)
                max_images = min(100, len(image_files))  # Limit to 100 images per class
                image_files = image_files[:max_images]
                
                for img_path in image_files:
                    try:
                        # Load and preprocess image
                        img = load_img(img_path, target_size=(self.img_height, self.img_width))
                        img_array = img_to_array(img) / 255.0
                        
                        # Split into train/val (80/20)
                        if np.random.random() < 0.8:
                            X_train.append(img_array)
                            y_train.append(class_idx)
                        else:
                            X_val.append(img_array)
                            y_val.append(class_idx)
                    except Exception as e:
                        print(f"Error loading {img_path}: {e}")
        
        # Load test data
        test_path = os.path.join(self.data_dir, 'test')
        for folder_name, class_idx in folder_mapping.items():
            folder_path = os.path.join(test_path, folder_name)
            if os.path.exists(folder_path):
                image_files = glob.glob(os.path.join(folder_path, '*.jpg'))
                print(f"Found {len(image_files)} images in {self.class_names[class_idx]} (test)")
                
                # Limit test images too
                max_images = min(50, len(image_files))
                image_files = image_files[:max_images]
                
                for img_path in image_files:
                    try:
                        img = load_img(img_path, target_size=(self.img_height, self.img_width))
                        img_array = img_to_array(img) / 255.0
                        X_test.append(img_array)
                        y_test.append(class_idx)
                    except Exception as e:
                        print(f"Error loading {img_path}: {e}")
        
        # Convert to numpy arrays
        X_train = np.array(X_train)
        X_val = np.array(X_val)
        X_test = np.array(X_test)
        
        # Convert labels to categorical
        y_train = keras.utils.to_categorical(y_train, self.num_classes)
        y_val = keras.utils.to_categorical(y_val, self.num_classes)
        y_test = keras.utils.to_categorical(y_test, self.num_classes)
        
        print(f"✅ Data loaded successfully!")
        print(f"Training data: {X_train.shape}")
        print(f"Validation data: {X_val.shape}")
        print(f"Test data: {X_test.shape}")
        
        return (X_train, y_train), (X_val, y_val), (X_test, y_test)
    
    def build_efficient_model(self):
        """Build an efficient CNN model"""
        print("🏗️ Building efficient CNN model...")
        
        model = keras.Sequential([
            # Input layer
            layers.Input(shape=(self.img_height, self.img_width, 3)),
            
            # First conv block
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Second conv block
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Third conv block
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(0.25),
            
            # Fourth conv block
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.GlobalAveragePooling2D(),
            
            # Dense layers
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            
            # Output layer
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        # Compile model
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy', 'precision', 'recall']
        )
        
        self.model = model
        print("✅ Model built successfully!")
        return model
    
    def train_model(self, train_data, val_data, epochs=20):
        """Train the CNN model"""
        print("🚀 Starting model training...")
        
        X_train, y_train = train_data
        X_val, y_val = val_data
        
        # Callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_accuracy',
                patience=5,
                restore_best_weights=True,
                verbose=1
            ),
            ModelCheckpoint(
                'production_ecg_model.h5',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=3,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        # Train model
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=self.batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def evaluate_model(self, test_data):
        """Evaluate model performance"""
        print("📊 Evaluating model...")
        
        X_test, y_test = test_data
        
        # Predictions
        predictions = self.model.predict(X_test)
        predicted_classes = np.argmax(predictions, axis=1)
        true_classes = np.argmax(y_test, axis=1)
        
        # Accuracy
        accuracy = accuracy_score(true_classes, predicted_classes)
        print(f"Test Accuracy: {accuracy:.4f}")
        
        # Classification report
        print("\nClassification Report:")
        report = classification_report(
            true_classes, 
            predicted_classes, 
            target_names=self.class_names
        )
        print(report)
        
        return accuracy, report
    
    def save_model(self, filepath='production_ecg_model.keras'):
        """Save the trained model"""
        if self.model:
            self.model.save(filepath)
            print(f"✅ Model saved as {filepath}")
    
    def load_model(self, filepath='production_ecg_model.keras'):
        """Load a pre-trained model"""
        try:
            self.model = keras.models.load_model(filepath)
            print(f"✅ Model loaded from {filepath}")
            return True
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            return False
    
    def preprocess_image(self, image):
        """Preprocess image for prediction"""
        try:
            if isinstance(image, Image.Image):
                image = np.array(image)
            
            # Convert to RGB if needed
            if len(image.shape) == 3 and image.shape[2] == 4:
                image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
            elif len(image.shape) == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            
            # Resize and normalize
            image = cv2.resize(image, (self.img_width, self.img_height))
            image = image.astype(np.float32) / 255.0
            image = np.expand_dims(image, axis=0)
            
            return image
        except Exception as e:
            print(f"Error preprocessing image: {e}")
            return None
    
    def predict_ecg(self, image):
        """Make prediction on ECG image"""
        if self.model is None:
            return "❌ Model not loaded", None, "Please train the model first."
        
        if image is None:
            return "❌ Please upload an ECG image", None, ""
        
        try:
            # Preprocess image
            processed_image = self.preprocess_image(image)
            if processed_image is None:
                return "❌ Error processing image", None, ""
            
            # Make prediction
            predictions = self.model.predict(processed_image, verbose=0)
            predicted_class_idx = np.argmax(predictions[0])
            confidence = float(predictions[0][predicted_class_idx])
            predicted_class = self.class_names[predicted_class_idx]
            
            # Create confidence scores
            confidence_scores = {}
            for i, class_name in enumerate(self.class_names):
                confidence_scores[class_name] = float(predictions[0][i])
            
            # Generate medical recommendations
            medical_recommendations = self.get_medical_recommendations(predicted_class, confidence)
            
            result_text = f"""
🔍 **ECG Analysis Results**

**Predicted Condition:** {predicted_class}
**Confidence:** {confidence:.2%}

**Confidence Scores for All Classes:**
"""
            for class_name, score in confidence_scores.items():
                emoji = "🔴" if class_name == predicted_class else "⚪"
                result_text += f"{emoji} {class_name}: {score:.2%}\n"
            
            return result_text, confidence_scores, medical_recommendations
            
        except Exception as e:
            return f"❌ Error during prediction: {str(e)}", None, ""
    
    def get_medical_recommendations(self, condition, confidence):
        """Get medical recommendations using NVIDIA API with fallback"""
        try:
            # Try NVIDIA API first
            prompt = self.create_medical_prompt(condition, confidence)
            
            headers = {
                "Authorization": f"Bearer {self.nvidia_api_key}",
                "Content-Type": "application/json"
            }
            
            payload = {
                "model": "meta/llama-3.1-405b-instruct",
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a medical AI assistant specializing in cardiology. Provide helpful, evidence-based medical recommendations. Always include a disclaimer that this is not a substitute for professional medical advice."
                    },
                    {
                        "role": "user", 
                        "content": prompt
                    }
                ],
                "temperature": 0.7,
                "max_tokens": 1000,
                "top_p": 0.9
            }
            
            response = requests.post(self.nvidia_api_url, headers=headers, json=payload, timeout=30)
            
            if response.status_code == 200:
                result = response.json()
                return result['choices'][0]['message']['content']
            else:
                return self.get_fallback_recommendations(condition, confidence)
                
        except Exception as e:
            return self.get_fallback_recommendations(condition, confidence)
    
    def get_fallback_recommendations(self, condition, confidence):
        """Fallback medical recommendations"""
        recommendations = {
            'Normal': f"""
🟢 **Great News! Normal ECG Detected (Confidence: {confidence:.1%})**

**🏃‍♂️ Recommended Daily Exercises:**
- 30 minutes of moderate cardio (walking, cycling)
- Strength training 2-3 times per week
- Yoga or stretching exercises
- Swimming (excellent for heart health)

**🥗 Heart-Healthy Diet:**
- Fruits and vegetables (5-9 servings daily)
- Whole grains and fiber-rich foods
- Lean proteins (fish, poultry, beans)
- Limit saturated fats and sodium
- Stay hydrated (8 glasses of water daily)

**📅 Routine Care:**
- Annual cardiac check-up
- Blood pressure monitoring
- Cholesterol screening every 5 years

⚠️ **Medical Disclaimer:** This is for educational purposes only. Always consult healthcare providers for medical advice.
""",
            
            'Myocardial Infarction': f"""
🔴 **URGENT: Possible Myocardial Infarction Detected (Confidence: {confidence:.1%})**

⚠️ **EMERGENCY ACTION REQUIRED:**
- **CALL 911 IMMEDIATELY** if experiencing chest pain
- **Do NOT drive yourself** to the hospital
- **Chew aspirin** (if not allergic) while waiting for help
- **Stay calm** and sit upright

**💊 Common Post-MI Management (Informational):**
- Aspirin therapy
- Beta-blockers
- ACE inhibitors
- Statins

**🚨 CRITICAL:** This requires immediate medical attention.
""",
            
            'Abnormal Heartbeat': f"""
🟡 **Abnormal Heartbeat Pattern Detected (Confidence: {confidence:.1%})**

**📞 When to Seek Medical Attention:**
- Chest pain or discomfort
- Severe shortness of breath
- Dizziness or fainting

**🏃‍♂️ Safe Exercise Guidelines:**
- Low to moderate intensity activities
- Monitor heart rate during activity
- Walking, gentle cycling, swimming

**⚠️ Important:** Consult a cardiologist for proper evaluation.
""",
            
            'History of MI': f"""
🟠 **ECG Shows History of MI Pattern (Confidence: {confidence:.1%})**

**🏥 Ongoing Cardiac Care:**
- Regular cardiology follow-ups
- Medication compliance crucial
- Risk factor management

**🏋️‍♂️ Cardiac Rehabilitation Program:**
- Structured exercise training
- Nutritional counseling
- Risk factor education

**Focus:** Long-term heart health and prevention.
"""
        }
        
        return recommendations.get(condition, f"General cardiac health recommendations for {condition}.")
    
    def create_medical_prompt(self, condition, confidence):
        """Create medical prompt for NVIDIA API"""
        return f"""
The ECG analysis shows {condition} with {confidence:.1%} confidence.

Please provide comprehensive medical recommendations including:
1. Immediate actions needed (if any)
2. Recommended medications (general information)
3. Exercise and lifestyle recommendations
4. Dietary advice
5. Follow-up care suggestions
6. When to seek medical attention

Include appropriate medical disclaimers.
"""
    
    def create_gradio_interface(self):
        """Create Gradio interface"""
        with gr.Blocks(title="ECG Classification & Medical Recommendations") as interface:
            gr.Markdown("""
            # 🫀 ECG Classification & Medical Recommendations
            
            Upload an ECG image to get AI-powered classification and personalized medical recommendations.
            
            **⚠️ Important Medical Disclaimer:** This tool is for educational purposes only and should not replace professional medical advice, diagnosis, or treatment. Always consult with qualified healthcare providers for medical concerns.
            """)
            
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("## 📤 Upload ECG Image")
                    image_input = gr.Image(
                        type="pil",
                        label="Upload ECG Image",
                        height=300
                    )
                    
                    predict_btn = gr.Button(
                        "🔍 Analyze ECG", 
                        variant="primary",
                        size="lg"
                    )
                
                with gr.Column(scale=2):
                    gr.Markdown("## 📊 Analysis Results")
                    result_text = gr.Textbox(
                        label="Classification Results",
                        lines=8,
                        max_lines=15
                    )
                    
                    confidence_plot = gr.Label(
                        label="Confidence Scores",
                        num_top_classes=4
                    )
            
            gr.Markdown("## 💊 Medical Recommendations")
            medical_output = gr.Textbox(
                label="AI-Powered Medical Recommendations",
                lines=15,
                max_lines=25,
                placeholder="Medical recommendations will appear here after ECG analysis..."
            )
            
            gr.Markdown("""
            ### 🚨 Emergency Contacts
            **If experiencing cardiac symptoms:**
            - **Call Emergency Services: 911 (US), 108 (India)**
            - **Contact your cardiologist immediately**
            - **Go to the nearest emergency room**
            """)
            
            # Connect prediction function
            predict_btn.click(
                fn=self.predict_ecg,
                inputs=[image_input],
                outputs=[result_text, confidence_plot, medical_output]
            )
            
            gr.Markdown("""
            ---
            **Powered by:** Deep Learning CNN Model + NVIDIA AI API | **Created by:** AI Assistant | **Date:** October 2025
            """)
        
        return interface
    
    def launch_app(self, share=True):
        """Launch the Gradio app"""
        interface = self.create_gradio_interface()
        interface.launch(
            share=share,
            server_name="0.0.0.0",
            server_port=7860,
            show_error=True
        )

def main():
    """Main function to run the complete system"""
    print("🫀 ECG CARDIOVASCULAR DISEASE PREDICTION SYSTEM")
    print("=" * 60)
    
    # Initialize system
    system = ProductionECGSystem()
    
    # Try to load existing model
    if system.load_model('production_ecg_model.keras'):
        print("✅ Existing model loaded successfully!")
    else:
        print("🔄 No existing model found. Training new model...")
        
        # Load data
        train_data, val_data, test_data = system.load_data_manually()
        
        # Build model
        system.build_efficient_model()
        
        # Train model
        history = system.train_model(train_data, val_data, epochs=15)
        
        # Evaluate model
        accuracy, report = system.evaluate_model(test_data)
        
        # Save model
        system.save_model('production_ecg_model.keras')
        
        print(f"✅ Model training completed! Final accuracy: {accuracy:.4f}")
    
    # Launch Gradio app
    print("🚀 Launching Gradio interface...")
    system.launch_app(share=True)

if __name__ == "__main__":
    main()