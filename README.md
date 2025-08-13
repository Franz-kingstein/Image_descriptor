# Image Description Project

This Python project analyzes images and generates detailed descriptions using AI and computer vision models.

## Features

- Image captioning with the BLIP model (Hugging Face Transformers)
- Dominant color and brightness analysis
- Basic object detection via edge complexity
- Enhanced textual descriptions
- Support for local files and image URLs
- Interactive command-line interface
- Example script demonstrating usage

## Setup Instructions

1. Create a virtual environment:

   ```bash
   python3 -m venv .venv
   ```

2. Activate the virtual environment:

   ```bash
   source .venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Interactive Mode

Run the interactive image description interface:

```bash
python image_descriptor.py
```

Follow the prompts to enter image paths or URLs.

### Example Script

A sample script shows how to use the `ImageDescriptor` class:

```bash
python example.py
```

## Project Structure

- `image_descriptor.py` - Core library for loading, analyzing, and describing images.
- `example.py` - Simple example demonstrating basic usage.
- `requirements.txt` - Project dependencies.
- `.github/copilot-instructions.md` - Custom instructions for GitHub Copilot.
- `.vscode/tasks.json` - VS Code tasks for common workflows.

## VS Code Tasks

Open the Command Palette (Ctrl+Shift+P) and run the following tasks:

- **Install Dependencies** - Installs required Python packages.
- **Run Interactive Mode** - Launches the interactive CLI.
- **Run Example** - Executes the example script.

## Notes

- Ensure you have an internet connection to download the BLIP model and any sample image URLs.
- For large images, consider resizing before analysis to improve performance.
