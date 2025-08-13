"""
Image Description Project

This project provides AI-powered image description capabilities using computer vision
and natural language processing models. It can analyze images and generate detailed
descriptions of their contents, including objects, scenes, colors, and context.

Features:
- Support for multiple image formats (JPEG, PNG, WEBP, etc.)
- Object detection and recognition
- Scene understanding
- Color analysis
- Detailed textual descriptions
- Simple Python interface

Author: Franz
Date: July 2025
"""

import os
import cv2
import numpy as np
from PIL import Image
import torch
from transformers import BlipProcessor, BlipForConditionalGeneration
import matplotlib.pyplot as plt
from typing import Union, Dict, List
import requests
from io import BytesIO


class ImageDescriptor:
    """
    A class for generating detailed descriptions of images using AI models.
    """
    
    def __init__(self, model_name: str = "Salesforce/blip-image-captioning-base"):
        """
        Initialize the ImageDescriptor with a pre-trained model.
        
        Args:
            model_name: The name of the pre-trained model to use
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # Load the BLIP model for image captioning
        self.processor = BlipProcessor.from_pretrained(model_name)
        self.model = BlipForConditionalGeneration.from_pretrained(model_name)
        self.model.to(self.device)
        
    def load_image(self, image_path: Union[str, bytes]) -> Image.Image:
        """
        Load an image from file path or URL.
        
        Args:
            image_path: Path to image file or URL
            
        Returns:
            PIL Image object
        """
        try:
            if isinstance(image_path, str):
                if image_path.startswith(('http://', 'https://')):
                    # Load from URL
                    response = requests.get(image_path)
                    image = Image.open(BytesIO(response.content))
                else:
                    # Load from file
                    image = Image.open(image_path)
            else:
                # Load from bytes
                image = Image.open(BytesIO(image_path))
                
            # Convert to RGB if necessary
            if image.mode != 'RGB':
                image = image.convert('RGB')
                
            return image
        except Exception as e:
            raise ValueError(f"Error loading image: {str(e)}")
    
    def analyze_colors(self, image: Image.Image) -> Dict[str, any]:
        """
        Analyze the dominant colors in an image.
        
        Args:
            image: PIL Image object
            
        Returns:
            Dictionary with color analysis results
        """
        # Convert to numpy array
        img_array = np.array(image)
        
        # Calculate average colors
        avg_color = np.mean(img_array, axis=(0, 1))
        
        # Determine dominant color
        dominant_color = "unknown"
        if avg_color[0] > avg_color[1] and avg_color[0] > avg_color[2]:
            if avg_color[0] > 150:
                dominant_color = "red"
            else:
                dominant_color = "dark red"
        elif avg_color[1] > avg_color[0] and avg_color[1] > avg_color[2]:
            if avg_color[1] > 150:
                dominant_color = "green"
            else:
                dominant_color = "dark green"
        elif avg_color[2] > avg_color[0] and avg_color[2] > avg_color[1]:
            if avg_color[2] > 150:
                dominant_color = "blue"
            else:
                dominant_color = "dark blue"
        else:
            # Mixed colors
            total_brightness = sum(avg_color)
            if total_brightness > 400:
                dominant_color = "bright/light"
            elif total_brightness < 200:
                dominant_color = "dark"
            else:
                dominant_color = "neutral"
        
        return {
            "average_rgb": avg_color.tolist(),
            "dominant_color": dominant_color,
            "brightness": float(np.mean(avg_color))
        }
    
    def detect_objects(self, image: Image.Image) -> List[str]:
        """
        Basic object detection using image analysis.
        
        Args:
            image: PIL Image object
            
        Returns:
            List of detected objects/features
        """
        # Convert to OpenCV format
        cv_image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        
        # Basic edge detection to identify potential objects
        gray = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        
        # Count edge pixels to estimate complexity
        edge_count = np.sum(edges > 0)
        total_pixels = edges.shape[0] * edges.shape[1]
        edge_ratio = edge_count / total_pixels
        
        objects = []
        if edge_ratio > 0.1:
            objects.append("complex scene with multiple objects")
        elif edge_ratio > 0.05:
            objects.append("moderate detail")
        else:
            objects.append("simple composition")
            
        return objects
    
    def generate_description(self, image_path: Union[str, bytes], 
                           include_analysis: bool = True) -> Dict[str, any]:
        """
        Generate a comprehensive description of an image.
        
        Args:
            image_path: Path to image file, URL, or image bytes
            include_analysis: Whether to include detailed analysis
            
        Returns:
            Dictionary containing the description and analysis
        """
        try:
            # Load the image
            image = self.load_image(image_path)
            
            # Generate caption using BLIP model
            inputs = self.processor(image, return_tensors="pt").to(self.device)
            
            with torch.no_grad():
                out = self.model.generate(**inputs, max_length=100, num_return_sequences=1)
                caption = self.processor.decode(out[0], skip_special_tokens=True)
            
            result = {
                "main_description": caption,
                "image_size": image.size,
            }
            
            if include_analysis:
                # Add color analysis
                color_info = self.analyze_colors(image)
                result["color_analysis"] = color_info
                
                # Add object detection
                objects = self.detect_objects(image)
                result["detected_features"] = objects
                
                # Generate enhanced description
                enhanced_desc = f"{caption}. "
                enhanced_desc += f"The image has {color_info['dominant_color']} tones "
                enhanced_desc += f"and appears to be {'bright' if color_info['brightness'] > 150 else 'dark'}. "
                enhanced_desc += f"The composition shows {', '.join(objects)}."
                
                result["enhanced_description"] = enhanced_desc
            
            return result
            
        except Exception as e:
            return {"error": f"Failed to process image: {str(e)}"}
    
    def display_image_with_description(self, image_path: Union[str, bytes]):
        """
        Display an image alongside its generated description.
        
        Args:
            image_path: Path to image file, URL, or image bytes
        """
        try:
            image = self.load_image(image_path)
            description_result = self.generate_description(image_path)
            
            # Create figure with subplots
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
            
            # Display image
            ax1.imshow(image)
            ax1.axis('off')
            ax1.set_title('Input Image')
            
            # Display description
            ax2.axis('off')
            description_text = f"Main Description:\n{description_result.get('main_description', 'N/A')}\n\n"
            
            if 'enhanced_description' in description_result:
                description_text += f"Enhanced Description:\n{description_result['enhanced_description']}\n\n"
            
            if 'color_analysis' in description_result:
                color_info = description_result['color_analysis']
                description_text += f"Color Analysis:\n"
                description_text += f"- Dominant color: {color_info['dominant_color']}\n"
                description_text += f"- Brightness: {color_info['brightness']:.1f}\n\n"
                
            if 'detected_features' in description_result:
                description_text += f"Detected Features:\n"
                for feature in description_result['detected_features']:
                    description_text += f"- {feature}\n"
            
            ax2.text(0, 1, description_text, transform=ax2.transAxes, 
                    fontsize=10, verticalalignment='top', wrap=True)
            ax2.set_title('AI Generated Description')
            
            plt.tight_layout()
            plt.show()
            
        except Exception as e:
            print(f"Error displaying image: {str(e)}")


def main():
    """
    Main function to demonstrate the image description capabilities.
    """
    print("🖼️  Image Description Project")
    print("=" * 50)
    
    # Initialize the image descriptor
    print("Loading AI model...")
    descriptor = ImageDescriptor()
    print("✅ Model loaded successfully!")
    
    # Example usage
    print("\n📝 Example Usage:")
    print("1. To describe an image from file:")
    print("   result = descriptor.generate_description('path/to/your/image.jpg')")
    print("\n2. To describe an image from URL:")
    print("   result = descriptor.generate_description('https://example.com/image.jpg')")
    print("\n3. To display image with description:")
    print("   descriptor.display_image_with_description('path/to/your/image.jpg')")
    
    # Interactive mode
    print("\n🔄 Interactive Mode:")
    while True:
        image_input = input("\nEnter image path/URL (or 'quit' to exit): ").strip()
        
        if image_input.lower() in ['quit', 'exit', 'q']:
            break
            
        if not image_input:
            print("Please enter a valid image path or URL.")
            continue
            
        try:
            print("🔍 Analyzing image...")
            result = descriptor.generate_description(image_input)
            
            if 'error' in result:
                print(f"❌ Error: {result['error']}")
            else:
                print("\n📋 Results:")
                print("-" * 30)
                print(f"Main Description: {result['main_description']}")
                
                if 'enhanced_description' in result:
                    print(f"\nEnhanced Description: {result['enhanced_description']}")
                
                if 'color_analysis' in result:
                    color_info = result['color_analysis']
                    print(f"\nColor Analysis:")
                    print(f"  - Dominant color: {color_info['dominant_color']}")
                    print(f"  - Brightness level: {color_info['brightness']:.1f}")
                
                print(f"\nImage size: {result['image_size'][0]}x{result['image_size'][1]} pixels")
                
        except Exception as e:
            print(f"❌ Error processing image: {str(e)}")


if __name__ == "__main__":
    main()
