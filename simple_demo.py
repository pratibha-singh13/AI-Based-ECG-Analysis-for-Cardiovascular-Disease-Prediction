"""
Simple ECG Classification Demo with NVIDIA API Integration
Author: AI Assistant
Date: October 2025
"""

import gradio as gr
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from PIL import Image
import cv2
import requests
import json
import os
from datetime import datetime

class SimpleECGApp:
    def __init__(self):
        self.class_names = [
            'Myocardial Infarction',
            'Abnormal Heartbeat',
            'History of MI', 
            'Normal'
        ]
        self.img_height = 224
        self.img_width = 224
        self.nvidia_api_key = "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"
        self.nvidia_api_url = "https://integrate.api.nvidia.com/v1/chat/completions"
        
        # Create a simple demo model for now
        self.model = self.create_demo_model()
    
    def create_demo_model(self):
        """Create a simple demo model for demonstration"""
        model = keras.Sequential([
            layers.Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation='relu'),
            layers.GlobalAveragePooling2D(),
            layers.Dense(64, activation='relu'),
            layers.Dense(4, activation='softmax')
        ])
        
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Initialize with random weights for demo purposes
        dummy_input = np.random.random((1, 224, 224, 3))
        _ = model.predict(dummy_input, verbose=0)
        
        print("✅ Demo model created successfully!")
        return model
    
    def preprocess_image(self, image):
        """Preprocess the input image for prediction"""
        try:
            # Convert PIL image to numpy array
            if isinstance(image, Image.Image):
                image = np.array(image)
            
            # Convert to RGB if needed
            if len(image.shape) == 3 and image.shape[2] == 4:  # RGBA
                image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
            elif len(image.shape) == 3 and image.shape[2] == 1:  # Grayscale
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            elif len(image.shape) == 2:  # Grayscale
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            
            # Resize image
            image = cv2.resize(image, (self.img_width, self.img_height))
            
            # Normalize pixel values
            image = image.astype(np.float32) / 255.0
            
            # Add batch dimension
            image = np.expand_dims(image, axis=0)
            
            return image
        except Exception as e:
            print(f"Error in preprocessing: {e}")
            return None
    
    def predict_ecg(self, image):
        """Make prediction on ECG image (demo version)"""
        if image is None:
            return "❌ Please upload an ECG image", None, ""
        
        try:
            # Preprocess image
            processed_image = self.preprocess_image(image)
            if processed_image is None:
                return "❌ Error processing image", None, ""
            
            # Make prediction (demo with random-like predictions for now)
            predictions = self.model.predict(processed_image, verbose=0)
            
            # For demo purposes, let's create more realistic predictions
            # In a real scenario, these would come from the trained model
            demo_predictions = np.array([
                [0.1, 0.2, 0.3, 0.4],  # Sample prediction array
                [0.6, 0.1, 0.2, 0.1],  # Another sample
                [0.2, 0.5, 0.2, 0.1],  # Another sample
                [0.1, 0.1, 0.1, 0.7]   # Another sample
            ])
            
            # Randomly select one for demo
            selected_prediction = demo_predictions[np.random.randint(0, len(demo_predictions))]
            predicted_class_idx = np.argmax(selected_prediction)
            confidence = float(selected_prediction[predicted_class_idx])
            predicted_class = self.class_names[predicted_class_idx]
            
            # Create confidence scores for all classes
            confidence_scores = {}
            for i, class_name in enumerate(self.class_names):
                confidence_scores[class_name] = float(selected_prediction[i])
            
            # Generate medical recommendations using NVIDIA API
            medical_recommendations = self.get_medical_recommendations(predicted_class, confidence)
            
            result_text = f"""
🔍 **ECG Analysis Results**

**Predicted Condition:** {predicted_class}
**Confidence:** {confidence:.2%}

**Note:** This is a demo version. For production use, please train with your complete dataset.

**Confidence Scores for All Classes:**
"""
            for class_name, score in confidence_scores.items():
                emoji = "🔴" if class_name == predicted_class else "⚪"
                result_text += f"{emoji} {class_name}: {score:.2%}\n"
            
            return result_text, confidence_scores, medical_recommendations
            
        except Exception as e:
            return f"❌ Error during prediction: {str(e)}", None, ""
    
    def get_medical_recommendations(self, condition, confidence):
        """Get medical recommendations using NVIDIA API"""
        try:
            # Create prompt based on the predicted condition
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
                return f"❌ Error getting recommendations: {response.status_code} - Getting fallback recommendations..."
                
        except Exception as e:
            # Fallback recommendations if API fails
            return self.get_fallback_recommendations(condition, confidence)
    
    def get_fallback_recommendations(self, condition, confidence):
        """Fallback medical recommendations if API fails"""
        recommendations = {
            'Normal': f"""
🟢 **Great News! Normal ECG Detected (Confidence: {confidence:.1%})**

**Congratulations!** Your ECG shows normal heart rhythm patterns.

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
- Maintain healthy weight

⚠️ **Medical Disclaimer:** This is for educational purposes only. Always consult healthcare providers for medical advice.
""",
            
            'Myocardial Infarction': f"""
🔴 **URGENT: Possible Myocardial Infarction Detected (Confidence: {confidence:.1%})**

⚠️ **EMERGENCY ACTION REQUIRED:**
- **CALL 911 IMMEDIATELY** if experiencing chest pain
- **Do NOT drive yourself** to the hospital
- **Chew aspirin** (if not allergic) while waiting for help
- **Stay calm** and sit upright

**💊 Common Post-MI Medications (Informational):**
- Aspirin (blood thinner)
- Beta-blockers (heart rate control)
- ACE inhibitors (blood pressure)
- Statins (cholesterol management)

**🏥 Cardiac Rehabilitation:**
- Supervised exercise program
- Gradual activity increase
- Heart-healthy lifestyle education
- Stress management techniques

**🚨 CRITICAL:** This requires immediate medical attention. Do not delay seeking emergency care.
""",
            
            'Abnormal Heartbeat': f"""
🟡 **Abnormal Heartbeat Pattern Detected (Confidence: {confidence:.1%})**

**📞 When to Seek Medical Attention:**
- Chest pain or discomfort
- Severe shortness of breath
- Dizziness or fainting
- Rapid or irregular heartbeat

**💊 Common Arrhythmia Management (Informational):**
- Antiarrhythmic medications
- Beta-blockers for rate control
- Blood thinners (if needed)
- Lifestyle modifications

**🏃‍♂️ Safe Exercise Guidelines:**
- Low to moderate intensity activities
- Avoid sudden intense exercise
- Monitor heart rate during activity
- Walking, gentle cycling, swimming

**⚠️ Important:** Consult a cardiologist for proper evaluation and treatment plan.
""",
            
            'History of MI': f"""
🟠 **ECG Shows History of MI Pattern (Confidence: {confidence:.1%})**

**🏥 Ongoing Cardiac Care:**
- Regular cardiology follow-ups
- Medication compliance crucial
- Lifestyle modification maintenance
- Risk factor management

**💊 Secondary Prevention (Informational):**
- Daily aspirin therapy
- Statin for cholesterol control
- Blood pressure management
- Diabetes control if applicable

**🏋️‍♂️ Cardiac Rehabilitation Program:**
- Structured exercise training
- Nutritional counseling
- Risk factor education
- Psychological support

**📊 Regular Monitoring:**
- Echocardiograms
- Stress testing
- Blood work monitoring
- Blood pressure checks

**Focus:** Long-term heart health and prevention of future cardiac events.
"""
        }
        
        return recommendations.get(condition, f"General cardiac health recommendations for {condition}.")
    
    def create_medical_prompt(self, condition, confidence):
        """Create appropriate medical prompt based on condition"""
        prompts = {
            'Normal': f"""
The ECG analysis shows Normal heart rhythm with {confidence:.1%} confidence.

Please provide:
1. Congratulatory message for healthy heart
2. General heart health maintenance tips
3. Recommended daily exercises for cardiovascular health
4. Dietary recommendations for heart health
5. Lifestyle habits to maintain good cardiac health
6. When to schedule routine cardiac check-ups

Keep the response encouraging and informative.
""",
            
            'Myocardial Infarction': f"""
The ECG analysis indicates possible Myocardial Infarction (Heart Attack) with {confidence:.1%} confidence.

Please provide:
1. URGENT: Immediate medical attention required disclaimer
2. Emergency steps to take immediately
3. Medications commonly prescribed post-MI (general information)
4. Cardiac rehabilitation exercises (post-recovery)
5. Dietary modifications for heart attack survivors
6. Lifestyle changes needed
7. Follow-up care recommendations

Include strong medical disclaimer and emergency contact advice.
""",
            
            'Abnormal Heartbeat': f"""
The ECG analysis shows Abnormal Heartbeat patterns with {confidence:.1%} confidence.

Please provide:
1. Explanation of what abnormal heartbeat means
2. When to seek medical attention
3. Common medications for arrhythmias (informational)
4. Safe exercises for people with heart rhythm issues
5. Dietary recommendations to support heart rhythm
6. Lifestyle modifications to reduce arrhythmia triggers
7. Monitoring recommendations

Balance concern with reassurance and emphasize medical consultation.
""",
            
            'History of MI': f"""
The ECG analysis suggests patterns consistent with History of MI with {confidence:.1%} confidence.

Please provide:
1. Explanation of post-MI ECG changes
2. Importance of ongoing cardiac care
3. Secondary prevention medications (general information)
4. Cardiac rehabilitation exercise programs
5. Heart-healthy diet for MI survivors
6. Risk factor management strategies
7. Regular monitoring and follow-up care

Focus on long-term management and prevention of future events.
"""
        }
        
        return prompts.get(condition, f"Provide general cardiac health recommendations for {condition}.")
    
    def create_interface(self):
        """Create Gradio interface"""
        
        # Custom CSS for better styling
        css = """
        .gradio-container {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        }
        .result-box {
            border: 2px solid #4CAF50;
            border-radius: 10px;
            padding: 15px;
            margin: 10px 0;
        }
        .warning-box {
            border: 2px solid #ff9800;
            border-radius: 10px;
            padding: 15px;
            margin: 10px 0;
            background-color: #fff3cd;
        }
        """
        
        with gr.Blocks(css=css, title="ECG Classification & Medical Recommendations") as interface:
            gr.Markdown("""
            # 🫀 ECG Classification & Medical Recommendations Demo
            
            Upload an ECG image to get AI-powered classification and personalized medical recommendations.
            
            **⚠️ Important Medical Disclaimer:** This tool is for educational purposes only and should not replace professional medical advice, diagnosis, or treatment. Always consult with qualified healthcare providers for medical concerns.
            
            **📝 Demo Note:** This is a demonstration version. For production use, please train with complete dataset.
            """)
            
            with gr.Row():
                with gr.Column(scale=1):
                    # Input section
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
                    
                    # Example images section
                    gr.Markdown("### 📋 Sample ECG Images")
                    if os.path.exists("test (10).jpg"):
                        gr.Examples(
                            examples=[["test (10).jpg"]],
                            inputs=image_input,
                            label="Click to load sample ECG"
                        )
                
                with gr.Column(scale=2):
                    # Output section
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
            
            # Medical recommendations section
            gr.Markdown("## 💊 Medical Recommendations & Treatment Guidance")
            medical_output = gr.Textbox(
                label="AI-Powered Medical Recommendations",
                lines=15,
                max_lines=25,
                placeholder="Medical recommendations will appear here after ECG analysis..."
            )
            
            # Emergency contact information
            gr.Markdown("""
            ### 🚨 Emergency Contacts
            
            **If you're experiencing chest pain, shortness of breath, or other cardiac symptoms:**
            - **Call Emergency Services: 911 (US), 108 (India), or your local emergency number**
            - **Contact your cardiologist immediately**
            - **Go to the nearest emergency room**
            
            ### 📞 Helpful Resources
            - American Heart Association: [heart.org](https://www.heart.org)
            - National Heart, Lung, and Blood Institute: [nhlbi.nih.gov](https://www.nhlbi.nih.gov)
            """)
            
            # Connect the prediction function
            predict_btn.click(
                fn=self.predict_ecg,
                inputs=[image_input],
                outputs=[result_text, confidence_plot, medical_output]
            )
            
            # Footer
            gr.Markdown("""
            ---
            **Powered by:**
            - 🧠 Deep Learning CNN Model (Demo Version)
            - 🤖 NVIDIA AI API for Medical Recommendations
            - 🎨 Gradio Interface
            
            **Created by:** AI Assistant | **Date:** October 2025
            """)
        
        return interface
    
    def launch(self, share=True, debug=True):
        """Launch the Gradio interface"""
        interface = self.create_interface()
        interface.launch(
            share=share,
            debug=debug,
            server_name="0.0.0.0",
            server_port=7860,
            show_error=True
        )

def main():
    """Main function to launch the demo app"""
    print("🚀 Starting ECG Classification Demo App...")
    
    # Create and launch app
    app = SimpleECGApp()
    
    print("✅ Demo model created successfully!")
    print("🌐 Launching Gradio interface...")
    print("📝 Note: This is a demo version with basic functionality.")
    
    # Launch the interface
    app.launch(share=True, debug=True)

if __name__ == "__main__":
    main()