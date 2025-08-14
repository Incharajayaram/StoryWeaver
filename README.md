# StoryWeaver

An AI-powered story generation web application that creates short stories with accompanying character and background images based on user prompts.

![StoryWeaver Demo](image.png)

## Features

- **AI Story Generation**: Creates engaging short stories based on user prompts using GPT-2
- **Character Generation**: Automatically generates character descriptions from the story
- **Background Generation**: Creates scene descriptions that match the story setting
- **Image Generation**: Generates character and background images using free AI services
- **Smart Image Compositing**: Removes character backgrounds and merges with scene backgrounds
- **Beautiful UI**: Modern, responsive interface with gradient backgrounds and animations

## Technology Stack

- **Backend**: Django 5.0
- **AI/ML**: 
  - LangChain for story generation pipeline
  - Transformers (GPT-2) for text generation
  - Pollinations.ai for free image generation
  - rembg for background removal
- **Frontend**: HTML5, CSS3 with custom animations
- **Image Processing**: Pillow, rembg

## Installation

### Prerequisites

- Python 3.8 or higher
- pip (Python package installer)
- Virtual environment (recommended)

### Setup Instructions

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/StoryWeaver.git
   cd StoryWeaver
   ```

2. **Create and activate virtual environment**
   ```bash
   # Windows
   python -m venv venv
   venv\Scripts\activate

   # Linux/Mac
   python -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up Django**
   ```bash
   python manage.py migrate
   python manage.py collectstatic --noinput
   ```

5. **Create media directories**
   ```bash
   mkdir -p media/outputs
   ```

6. **(Optional) Set up environment variables**
   Create a `.env` file in the root directory:
   ```env
   SECRET_KEY=your-secret-key-here
   DEBUG=True
   ```

## Usage

1. **Start the development server**
   ```bash
   python manage.py runserver
   ```

2. **Access the application**
   Open your browser and navigate to `http://127.0.0.1:8000`

3. **Generate a story**
   - Enter a story prompt (e.g., "modern cinderella", "space adventure", "mystery in paris")
   - Click "Generate Story"
   - Wait for the AI to generate your story and images

## Project Structure

```
StoryWeaver/
├── generator/                 # Main Django app
│   ├── templates/            # HTML templates
│   ├── views.py             # Main view logic
│   ├── image_generator_free.py  # Image generation using free API
│   ├── image_compositor.py   # Background removal and compositing
│   └── model_loader.py      # Model loading utilities
├── media/                    # Generated images
│   └── outputs/             # Story output images
├── static/                   # Static files
├── storyweaver/             # Django project settings
├── manage.py                # Django management script
├── requirements.txt         # Python dependencies
├── remove_background_and_merge.py  # Standalone bg removal script
└── README.md               # This file
```

## Key Components

### Story Generation Pipeline

1. **Prompt Processing**: Extracts genre and adapts prompt for better results
2. **Story Generation**: Uses GPT-2 to generate a short story
3. **Character Extraction**: Analyzes story to create character description
4. **Background Extraction**: Analyzes story to create scene description
5. **Image Generation**: Creates images using Pollinations.ai (free, no API key)
6. **Image Compositing**: Removes character background and merges with scene

### Image Processing

The application uses advanced image processing:
- **Background Removal**: Uses `rembg` with U²-Net model
- **Smart Compositing**: Adds shadows and edge smoothing
- **Auto-positioning**: Centers character with proper scaling

## Configuration

### Model Selection

The application uses GPT-2 by default. You can change the model in `views.py`:
```python
MODEL_NAME = "gpt2-large"  # Options: "gpt2", "gpt2-medium", "gpt2-large"
```

### Image Generation Settings

Adjust image generation parameters in `image_generator_free.py`:
- Character scale: `scale=0.35` (35% of background width)
- Shadow effects: `shadow=True`
- Edge smoothing: `edge_blur=True`

## Troubleshooting

### Common Issues

1. **"Model not found" error**
   - The model will download automatically on first run
   - Ensure you have internet connection
   - Check available disk space (models can be 500MB-3GB)

2. **Image generation fails**
   - Check internet connection (uses online API)
   - The service may be temporarily unavailable
   - Falls back to placeholder images automatically

3. **Out of memory errors**
   - Use a smaller model (e.g., "gpt2" instead of "gpt2-large")
   - Close other applications
   - Consider using quantization (see advanced usage)

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

### Development Guidelines

1. Follow PEP 8 for Python code
2. Add comments for complex logic
3. Test changes thoroughly
4. Update documentation as needed

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- LangChain for the excellent framework
- Hugging Face for transformer models
- Pollinations.ai for free image generation
- The Django community

## Future Enhancements

- [ ] Multiple story styles/genres
- [ ] Story history and favorites
- [ ] Social sharing features
- [ ] Custom character positioning
- [ ] Voice narration
- [ ] Export to PDF/eBook
- [ ] Multi-language support

## Contact

For questions or feedback, please open an issue on GitHub.
