"""
ECG Image Classification using CNN
Author: AI Assistant
Date: October 2025
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import cv2
from PIL import Image
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

class ECGClassifier:
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.img_height = 224
        self.img_width = 224
        self.batch_size = 32
        self.num_classes = 4
        self.class_names = [
            'Myocardial Infarction',
            'Abnormal Heartbeat', 
            'History of MI',
            'Normal'
        ]
        self.model = None
        
    def load_and_preprocess_data(self):
        """Load and preprocess ECG images"""
        print("Loading and preprocessing data...")
        
        # Data generators with augmentation
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=10,
            width_shift_range=0.1,
            height_shift_range=0.1,
            horizontal_flip=False,  # ECG shouldn't be flipped horizontally
            zoom_range=0.1,
            fill_mode='nearest',
            validation_split=0.2
        )
        
        test_datagen = ImageDataGenerator(rescale=1./255)
        
        # Training data
        train_generator = train_datagen.flow_from_directory(
            os.path.join(self.data_dir, 'train'),
            target_size=(self.img_height, self.img_width),
            batch_size=self.batch_size,
            class_mode='categorical',
            subset='training',
            shuffle=True
        )
        
        # Validation data
        validation_generator = train_datagen.flow_from_directory(
            os.path.join(self.data_dir, 'train'),
            target_size=(self.img_height, self.img_width),
            batch_size=self.batch_size,
            class_mode='categorical',
            subset='validation',
            shuffle=True
        )
        
        # Test data
        test_generator = test_datagen.flow_from_directory(
            os.path.join(self.data_dir, 'test'),
            target_size=(self.img_height, self.img_width),
            batch_size=self.batch_size,
            class_mode='categorical',
            shuffle=False
        )
        
        return train_generator, validation_generator, test_generator
    
    def build_model(self):
        """Build CNN model with transfer learning"""
        print("Building CNN model...")
        
        # Base model with ResNet50
        base_model = ResNet50(
            weights='imagenet',
            include_top=False,
            input_shape=(self.img_height, self.img_width, 3)
        )
        
        # Freeze base model layers
        base_model.trainable = False
        
        # Add custom classification head
        model = keras.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.BatchNormalization(),
            layers.Dropout(0.5),
            layers.Dense(512, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.2),
            layers.Dense(self.num_classes, activation='softmax')
        ])
        
        # Compile model
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy', 'precision', 'recall']
        )
        
        self.model = model
        return model
    
    def train_model(self, train_gen, val_gen, epochs=50):
        """Train the CNN model"""
        print("Starting model training...")
        
        # Callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_accuracy',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            ModelCheckpoint(
                'best_ecg_model.h5',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            )
        ]
        
        # Train model
        history = self.model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=epochs,
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def fine_tune_model(self, train_gen, val_gen, epochs=20):
        """Fine-tune the model by unfreezing some layers"""
        print("Fine-tuning model...")
        
        # Unfreeze the top layers of the base model
        base_model = self.model.layers[0]
        base_model.trainable = True
        
        # Fine-tune from this layer onwards
        fine_tune_at = 100
        
        # Freeze all the layers before the `fine_tune_at` layer
        for layer in base_model.layers[:fine_tune_at]:
            layer.trainable = False
        
        # Use a lower learning rate for fine-tuning
        self.model.compile(
            optimizer=Adam(learning_rate=0.0001/10),
            loss='categorical_crossentropy',
            metrics=['accuracy', 'precision', 'recall']
        )
        
        # Callbacks for fine-tuning
        callbacks = [
            EarlyStopping(
                monitor='val_accuracy',
                patience=5,
                restore_best_weights=True,
                verbose=1
            ),
            ModelCheckpoint(
                'best_ecg_model_finetuned.h5',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            )
        ]
        
        # Continue training
        history_fine = self.model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=epochs,
            callbacks=callbacks,
            verbose=1
        )
        
        return history_fine
    
    def evaluate_model(self, test_gen):
        """Evaluate model performance"""
        print("Evaluating model...")
        
        # Predictions
        predictions = self.model.predict(test_gen)
        predicted_classes = np.argmax(predictions, axis=1)
        true_classes = test_gen.classes
        
        # Classification report
        print("\nClassification Report:")
        report = classification_report(
            true_classes, 
            predicted_classes, 
            target_names=self.class_names,
            output_dict=True
        )
        print(classification_report(true_classes, predicted_classes, target_names=self.class_names))
        
        # Confusion Matrix
        cm = confusion_matrix(true_classes, predicted_classes)
        
        # Plot confusion matrix
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=self.class_names, 
                   yticklabels=self.class_names)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return report, cm
    
    def plot_training_history(self, history, history_fine=None):
        """Plot training history"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Accuracy
        axes[0, 0].plot(history.history['accuracy'], label='Training Accuracy')
        axes[0, 0].plot(history.history['val_accuracy'], label='Validation Accuracy')
        if history_fine:
            axes[0, 0].plot(range(len(history.history['accuracy']), 
                                len(history.history['accuracy']) + len(history_fine.history['accuracy'])),
                          history_fine.history['accuracy'], label='Fine-tune Training Accuracy')
            axes[0, 0].plot(range(len(history.history['val_accuracy']), 
                                len(history.history['val_accuracy']) + len(history_fine.history['val_accuracy'])),
                          history_fine.history['val_accuracy'], label='Fine-tune Validation Accuracy')
        axes[0, 0].set_title('Model Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        
        # Loss
        axes[0, 1].plot(history.history['loss'], label='Training Loss')
        axes[0, 1].plot(history.history['val_loss'], label='Validation Loss')
        if history_fine:
            axes[0, 1].plot(range(len(history.history['loss']), 
                                len(history.history['loss']) + len(history_fine.history['loss'])),
                          history_fine.history['loss'], label='Fine-tune Training Loss')
            axes[0, 1].plot(range(len(history.history['val_loss']), 
                                len(history.history['val_loss']) + len(history_fine.history['val_loss'])),
                          history_fine.history['val_loss'], label='Fine-tune Validation Loss')
        axes[0, 1].set_title('Model Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        
        # Precision
        axes[1, 0].plot(history.history['precision'], label='Training Precision')
        axes[1, 0].plot(history.history['val_precision'], label='Validation Precision')
        axes[1, 0].set_title('Model Precision')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Precision')
        axes[1, 0].legend()
        
        # Recall
        axes[1, 1].plot(history.history['recall'], label='Training Recall')
        axes[1, 1].plot(history.history['val_recall'], label='Validation Recall')
        axes[1, 1].set_title('Model Recall')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Recall')
        axes[1, 1].legend()
        
        plt.tight_layout()
        plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_model(self, filepath='ecg_classifier_model.h5'):
        """Save the trained model"""
        self.model.save(filepath)
        print(f"Model saved as {filepath}")
    
    def load_model(self, filepath='ecg_classifier_model.h5'):
        """Load a pre-trained model"""
        self.model = keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")
        return self.model

def main():
    """Main training function"""
    # Initialize classifier
    data_dir = "dataset"
    classifier = ECGClassifier(data_dir)
    
    # Load data
    train_gen, val_gen, test_gen = classifier.load_and_preprocess_data()
    
    # Build model
    model = classifier.build_model()
    print(model.summary())
    
    # Train model
    print("Starting initial training...")
    history = classifier.train_model(train_gen, val_gen, epochs=30)
    
    # Fine-tune model
    print("Starting fine-tuning...")
    history_fine = classifier.fine_tune_model(train_gen, val_gen, epochs=15)
    
    # Plot training history
    classifier.plot_training_history(history, history_fine)
    
    # Evaluate model
    report, cm = classifier.evaluate_model(test_gen)
    
    # Save model
    classifier.save_model('final_ecg_model.h5')
    
    print("Training completed successfully!")
    
    return classifier, report

if __name__ == "__main__":
    classifier, report = main()