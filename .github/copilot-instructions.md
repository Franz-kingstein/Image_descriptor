<!-- Use this file to provide workspace-specific custom instructions to Copilot. For more details, visit https://code.visualstudio.com/docs/copilot/copilot-customization#_use-a-githubcopilotinstructionsmd-file -->

# Image Description Project - Copilot Instructions

This project is focused on computer vision and AI-powered image analysis. When providing code suggestions and assistance:

## Project Context

- This is a Python-based image description and analysis project
- Uses deep learning models (BLIP, transformers) for image captioning
- Integrates computer vision libraries (OpenCV, PIL) for image processing
- Designed for analyzing and describing images with detailed text output

## Code Style Guidelines

- Use clear, descriptive variable names related to image processing
- Include comprehensive docstrings for all functions and classes
- Handle errors gracefully, especially for image loading and model inference
- Use type hints for better code clarity and IDE support
- Follow Python PEP 8 style guidelines

## Key Technologies

- **AI/ML**: PyTorch, Transformers (Hugging Face), BLIP model
- **Computer Vision**: OpenCV, PIL (Pillow)
- **Data Processing**: NumPy, Matplotlib
- **Image Formats**: Support JPEG, PNG, WEBP, and other common formats

## Common Patterns

- Always validate image inputs before processing
- Use try-catch blocks for model inference and image operations
- Convert images to RGB format when necessary
- Handle both local files and URLs for image input
- Provide both simple and enhanced description outputs

## Focus Areas

- Image preprocessing and format handling
- Model optimization for inference speed
- Color analysis and object detection integration
- User-friendly error messages and feedback
- Memory-efficient image processing for large files

When suggesting code improvements or new features, prioritize:

1. Accuracy of image analysis
2. User experience and error handling
3. Performance optimization
4. Code maintainability and documentation
