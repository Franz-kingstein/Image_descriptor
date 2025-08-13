"""
Simple example demonstrating basic image description functionality.
This script shows how to use the ImageDescriptor class with a sample image.
"""

from image_descriptor import ImageDescriptor
import os


def main():
    """
    Simple example of using the image descriptor.
    """
    print("🖼️  Simple Image Description Example")
    print("=" * 40)
    
    # Initialize the descriptor
    print("Loading model...")
    descriptor = ImageDescriptor()
    
    # Example with a sample image URL (you can replace this with your own image)
    sample_image_url = "https://images.unsplash.com/photo-1507003211169-0a1dd7228f2d?w=500"
    
    print(f"\n🔍 Analyzing sample image from URL...")
    print(f"URL: {sample_image_url}")
    
    try:
        # Generate description
        result = descriptor.generate_description(sample_image_url, include_analysis=True)
        
        if 'error' in result:
            print(f"❌ Error: {result['error']}")
            return
        
        # Display results
        print("\n📋 Analysis Results:")
        print("-" * 30)
        print(f"📝 Main Description: {result['main_description']}")
        
        if 'enhanced_description' in result:
            print(f"\n✨ Enhanced Description: {result['enhanced_description']}")
        
        if 'color_analysis' in result:
            color_info = result['color_analysis']
            print(f"\n🎨 Color Analysis:")
            print(f"   • Dominant color: {color_info['dominant_color']}")
            print(f"   • Average brightness: {color_info['brightness']:.1f}")
            print(f"   • RGB values: {[int(x) for x in color_info['average_rgb']]}")
        
        if 'detected_features' in result:
            print(f"\n🔍 Detected Features:")
            for feature in result['detected_features']:
                print(f"   • {feature}")
        
        print(f"\n📏 Image Dimensions: {result['image_size'][0]} x {result['image_size'][1]} pixels")
        
        # Optionally display the image with matplotlib
        display_choice = input("\n🖼️  Would you like to display the image with description? (y/n): ")
        if display_choice.lower().startswith('y'):
            print("Opening image display...")
            descriptor.display_image_with_description(sample_image_url)
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        print("Make sure you have an internet connection to load the sample image.")
    
    print("\n✅ Example completed!")
    print("\n💡 To use with your own images:")
    print("   1. Replace the sample_image_url with your image path")
    print("   2. Or run: python image_descriptor.py for interactive mode")


if __name__ == "__main__":
    main()
