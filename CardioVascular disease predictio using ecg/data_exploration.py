"""
ECG Dataset Exploration and Visualization
Author: AI Assistant
Date: October 2025
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import cv2
from collections import Counter
import random

class ECGDataExplorer:
    def __init__(self, data_dir='dataset'):
        self.data_dir = data_dir
        self.class_names = [
            'ECG Images of Myocardial Infarction Patients (240x12=2880)',
            'ECG Images of Patient that have abnormal heartbeat (233x12=2796)',
            'ECG Images of Patient that have History of MI (172x12=2064)',
            'Normal Person ECG Images (284x12=3408)'
        ]
        self.simplified_names = [
            'Myocardial Infarction',
            'Abnormal Heartbeat',
            'History of MI',
            'Normal'
        ]
    
    def get_dataset_statistics(self):
        """Get comprehensive dataset statistics"""
        print("📊 ECG Dataset Analysis")
        print("=" * 50)
        
        stats = {}
        total_images = 0
        
        for split in ['train', 'test']:
            split_path = os.path.join(self.data_dir, split)
            stats[split] = {}
            split_total = 0
            
            print(f"\n{split.upper()} SET:")
            print("-" * 20)
            
            for i, class_name in enumerate(self.class_names):
                class_path = os.path.join(split_path, class_name)
                if os.path.exists(class_path):
                    count = len([f for f in os.listdir(class_path) if f.endswith('.jpg')])
                    stats[split][self.simplified_names[i]] = count
                    split_total += count
                    print(f"{self.simplified_names[i]}: {count} images")
                else:
                    stats[split][self.simplified_names[i]] = 0
                    print(f"{self.simplified_names[i]}: 0 images (folder not found)")
            
            stats[f'{split}_total'] = split_total
            total_images += split_total
            print(f"Total {split} images: {split_total}")
        
        stats['total_images'] = total_images
        print(f"\n🎯 OVERALL DATASET STATISTICS:")
        print(f"Total Images: {total_images}")
        print(f"Number of Classes: {len(self.simplified_names)}")
        
        return stats
    
    def visualize_dataset_distribution(self, stats):
        """Visualize dataset distribution"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. Class distribution in train set
        train_counts = [stats['train'][name] for name in self.simplified_names]
        axes[0, 0].bar(self.simplified_names, train_counts, color='lightblue', edgecolor='navy')
        axes[0, 0].set_title('Training Set - Class Distribution')
        axes[0, 0].set_ylabel('Number of Images')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for i, v in enumerate(train_counts):
            axes[0, 0].text(i, v + 50, str(v), ha='center', va='bottom')
        
        # 2. Class distribution in test set
        test_counts = [stats['test'][name] for name in self.simplified_names]
        axes[0, 1].bar(self.simplified_names, test_counts, color='lightcoral', edgecolor='darkred')
        axes[0, 1].set_title('Test Set - Class Distribution')
        axes[0, 1].set_ylabel('Number of Images')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for i, v in enumerate(test_counts):
            axes[0, 1].text(i, v + 50, str(v), ha='center', va='bottom')
        
        # 3. Overall class distribution (pie chart)
        total_counts = [train_counts[i] + test_counts[i] for i in range(len(self.simplified_names))]
        colors = ['#ff9999', '#66b3ff', '#99ff99', '#ffcc99']
        wedges, texts, autotexts = axes[1, 0].pie(total_counts, labels=self.simplified_names, autopct='%1.1f%%', 
                                                  colors=colors, startangle=90)
        axes[1, 0].set_title('Overall Class Distribution')
        
        # 4. Train vs Test comparison
        x = np.arange(len(self.simplified_names))
        width = 0.35
        
        axes[1, 1].bar(x - width/2, train_counts, width, label='Train', color='lightblue', edgecolor='navy')
        axes[1, 1].bar(x + width/2, test_counts, width, label='Test', color='lightcoral', edgecolor='darkred')
        axes[1, 1].set_title('Train vs Test Distribution')
        axes[1, 1].set_ylabel('Number of Images')
        axes[1, 1].set_xticks(x)
        axes[1, 1].set_xticklabels(self.simplified_names, rotation=45)
        axes[1, 1].legend()
        
        plt.tight_layout()
        plt.savefig('dataset_distribution.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return fig
    
    def display_sample_images(self, num_samples=3):
        """Display sample images from each class"""
        fig, axes = plt.subplots(len(self.simplified_names), num_samples, 
                                figsize=(15, 12))
        
        if len(self.simplified_names) == 1:
            axes = axes.reshape(1, -1)
        
        for class_idx, class_name in enumerate(self.class_names):
            class_path = os.path.join(self.data_dir, 'train', class_name)
            
            if os.path.exists(class_path):
                # Get random sample of images
                image_files = [f for f in os.listdir(class_path) if f.endswith('.jpg')]
                if len(image_files) >= num_samples:
                    sample_files = random.sample(image_files, num_samples)
                else:
                    sample_files = image_files
                
                for sample_idx, img_file in enumerate(sample_files):
                    if sample_idx < num_samples:
                        img_path = os.path.join(class_path, img_file)
                        try:
                            img = Image.open(img_path)
                            axes[class_idx, sample_idx].imshow(img, cmap='gray')
                            axes[class_idx, sample_idx].set_title(f'{self.simplified_names[class_idx]}\n{img_file}')
                            axes[class_idx, sample_idx].axis('off')
                        except Exception as e:
                            axes[class_idx, sample_idx].text(0.5, 0.5, f'Error loading\n{img_file}', 
                                                           ha='center', va='center')
                            axes[class_idx, sample_idx].axis('off')
                
                # Fill empty subplots if not enough samples
                for empty_idx in range(len(sample_files), num_samples):
                    axes[class_idx, empty_idx].text(0.5, 0.5, 'No Image', ha='center', va='center')
                    axes[class_idx, empty_idx].axis('off')
            else:
                # If class folder doesn't exist
                for sample_idx in range(num_samples):
                    axes[class_idx, sample_idx].text(0.5, 0.5, f'Folder not found:\n{class_name}', 
                                                   ha='center', va='center')
                    axes[class_idx, sample_idx].axis('off')
        
        plt.suptitle('Sample ECG Images from Each Class', fontsize=16, y=0.98)
        plt.tight_layout()
        plt.savefig('sample_images.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return fig
    
    def analyze_image_properties(self, sample_size=100):
        """Analyze image properties like dimensions, file sizes, etc."""
        print("\n🔍 IMAGE PROPERTIES ANALYSIS")
        print("=" * 40)
        
        properties = {
            'widths': [],
            'heights': [],
            'file_sizes': [],
            'aspect_ratios': [],
            'classes': []
        }
        
        for class_idx, class_name in enumerate(self.class_names):
            class_path = os.path.join(self.data_dir, 'train', class_name)
            
            if os.path.exists(class_path):
                image_files = [f for f in os.listdir(class_path) if f.endswith('.jpg')]
                
                # Sample images from this class
                sample_files = random.sample(image_files, min(sample_size // len(self.class_names), len(image_files)))
                
                for img_file in sample_files:
                    img_path = os.path.join(class_path, img_file)
                    try:
                        # Get file size
                        file_size = os.path.getsize(img_path) / 1024  # KB
                        properties['file_sizes'].append(file_size)
                        
                        # Get image dimensions
                        with Image.open(img_path) as img:
                            width, height = img.size
                            properties['widths'].append(width)
                            properties['heights'].append(height)
                            properties['aspect_ratios'].append(width / height)
                            properties['classes'].append(self.simplified_names[class_idx])
                    except Exception as e:
                        print(f"Error processing {img_file}: {e}")
        
        # Create DataFrame for analysis
        df = pd.DataFrame(properties)
        
        # Print statistics
        print(f"Analyzed {len(df)} images")
        print(f"\nDimensions Statistics:")
        print(f"Width - Mean: {np.mean(properties['widths']):.1f}, Std: {np.std(properties['widths']):.1f}")
        print(f"Height - Mean: {np.mean(properties['heights']):.1f}, Std: {np.std(properties['heights']):.1f}")
        print(f"File Size - Mean: {np.mean(properties['file_sizes']):.1f} KB")
        print(f"Aspect Ratio - Mean: {np.mean(properties['aspect_ratios']):.2f}")
        
        # Visualize properties
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Width distribution
        axes[0, 0].hist(properties['widths'], bins=20, edgecolor='black', alpha=0.7)
        axes[0, 0].set_title('Image Width Distribution')
        axes[0, 0].set_xlabel('Width (pixels)')
        axes[0, 0].set_ylabel('Frequency')
        
        # Height distribution
        axes[0, 1].hist(properties['heights'], bins=20, edgecolor='black', alpha=0.7)
        axes[0, 1].set_title('Image Height Distribution')
        axes[0, 1].set_xlabel('Height (pixels)')
        axes[0, 1].set_ylabel('Frequency')
        
        # File size distribution
        axes[1, 0].hist(properties['file_sizes'], bins=20, edgecolor='black', alpha=0.7)
        axes[1, 0].set_title('File Size Distribution')
        axes[1, 0].set_xlabel('File Size (KB)')
        axes[1, 0].set_ylabel('Frequency')
        
        # Aspect ratio by class
        df_clean = df.dropna()
        sns.boxplot(data=df_clean, x='classes', y='aspect_ratios', ax=axes[1, 1])
        axes[1, 1].set_title('Aspect Ratio by Class')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig('image_properties_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return df
    
    def generate_dataset_report(self):
        """Generate comprehensive dataset report"""
        print("🔍 GENERATING COMPREHENSIVE ECG DATASET REPORT")
        print("=" * 60)
        
        # Get statistics
        stats = self.get_dataset_statistics()
        
        # Visualize distribution
        self.visualize_dataset_distribution(stats)
        
        # Show sample images
        self.display_sample_images(num_samples=3)
        
        # Analyze image properties
        properties_df = self.analyze_image_properties(sample_size=200)
        
        # Generate summary report
        print("\n📋 DATASET SUMMARY REPORT")
        print("=" * 30)
        print(f"✅ Dataset successfully analyzed!")
        print(f"📊 Total Images: {stats['total_images']}")
        print(f"🎯 Number of Classes: {len(self.simplified_names)}")
        print(f"📚 Train Images: {stats['train_total']}")
        print(f"🧪 Test Images: {stats['test_total']}")
        
        print(f"\n🏷️ Class Distribution:")
        for name in self.simplified_names:
            total = stats['train'][name] + stats['test'][name]
            percentage = (total / stats['total_images']) * 100
            print(f"   {name}: {total} ({percentage:.1f}%)")
        
        print(f"\n✅ Dataset is ready for CNN training!")
        
        return stats, properties_df

def main():
    """Main function to run dataset exploration"""
    explorer = ECGDataExplorer()
    stats, properties_df = explorer.generate_dataset_report()
    
    return explorer, stats, properties_df

if __name__ == "__main__":
    explorer, stats, properties_df = main()