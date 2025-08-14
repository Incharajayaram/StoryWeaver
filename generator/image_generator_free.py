"""
Free image generation using Pollinations.ai API
No authentication required
"""
import os
import requests
from PIL import Image
from io import BytesIO
import urllib.parse

class FreeImageGenerator:
    def __init__(self):
        """Initialize with Pollinations.ai free API"""
        self.api_url = "https://image.pollinations.ai/prompt/"
        
    def generate_with_pollinations(self, prompt, width=512, height=512):
        """Generate image using Pollinations.ai free API"""
        try:
            # URL encode the prompt
            encoded_prompt = urllib.parse.quote(prompt)
            
            # Construct the URL with parameters
            url = f"{self.api_url}{encoded_prompt}?width={width}&height={height}&nologo=true"
            
            print(f"Requesting image from: {url[:100]}...")
            
            # Make request
            response = requests.get(url, timeout=30)
            
            if response.status_code == 200:
                print("Image generated successfully!")
                return Image.open(BytesIO(response.content))
            else:
                print(f"API Error: {response.status_code}")
                return None
                
        except Exception as e:
            print(f"Error calling Pollinations API: {e}")
            return None
    
    def generate_character_prompt(self, description, genre):
        """Create optimized character prompt from description"""
        style_map = {
            "fantasy": "fantasy art style, magical, detailed character portrait",
            "modern": "modern realistic portrait, contemporary style",
            "mystery": "noir style, mysterious character, dramatic lighting",
            "sci-fi": "futuristic character, sci-fi art style, cyberpunk",
            "adventure": "adventurous hero, dynamic pose, action style"
        }
        
        style = style_map.get(genre, "artistic character portrait")
        
        # Extract key visual elements (limit length for better results)
        desc_extract = description[:200].split('.')[0]
        
        return f"{desc_extract}, {style}, full body character, centered composition, high quality digital art"
    
    def generate_background_prompt(self, description, genre):
        """Create optimized background prompt from description"""
        style_map = {
            "fantasy": "fantasy landscape, magical atmosphere, epic scenery",
            "modern": "modern cityscape, contemporary urban environment",
            "mystery": "noir atmosphere, mysterious setting, moody lighting",
            "sci-fi": "futuristic environment, sci-fi landscape, neon lights",
            "adventure": "epic landscape, adventure setting, dramatic vista"
        }
        
        style = style_map.get(genre, "beautiful scenic background")
        
        # Extract key environmental elements
        desc_extract = description[:200].split('.')[0]
        
        return f"{desc_extract}, {style}, wide landscape shot, no people, environmental art, high quality"
    
    def generate_character_image(self, character_description, genre="fantasy"):
        """Generate character image"""
        prompt = self.generate_character_prompt(character_description, genre)
        print(f"Character prompt: {prompt[:100]}...")
        
        image = self.generate_with_pollinations(prompt)
        
        if image is None:
            # Create a simple placeholder as fallback
            print("Falling back to placeholder...")
            image = Image.new('RGB', (512, 512), color='lightblue')
        
        return image
    
    def generate_background_image(self, background_description, genre="fantasy"):
        """Generate background image"""
        prompt = self.generate_background_prompt(background_description, genre)
        print(f"Background prompt: {prompt[:100]}...")
        
        image = self.generate_with_pollinations(prompt)
        
        if image is None:
            # Create a simple placeholder as fallback
            print("Falling back to placeholder...")
            image = Image.new('RGB', (512, 512), color='lightgreen')
        
        return image
    
    def combine_images(self, character_img, background_img):
        """Combine character and background images"""
        # Ensure both images are RGBA
        bg = background_img.convert('RGBA')
        char = character_img.convert('RGBA')
        
        # Create a mask for the character (simple center crop)
        mask = Image.new('L', char.size, 0)
        from PIL import ImageDraw
        draw = ImageDraw.Draw(mask)
        
        # Create an elliptical mask for the character
        margin = 50
        draw.ellipse([margin, margin, char.width-margin, char.height-margin], fill=255)
        
        # Apply feathering to the mask for smoother blending
        from PIL import ImageFilter
        mask = mask.filter(ImageFilter.GaussianBlur(10))
        
        # Resize character to fit nicely
        char_width = int(bg.width * 0.4)
        char_height = int(char.height * (char_width / char.width))
        char = char.resize((char_width, char_height), Image.Resampling.LANCZOS)
        mask = mask.resize((char_width, char_height), Image.Resampling.LANCZOS)
        
        # Position character
        x_pos = (bg.width - char_width) // 2
        y_pos = bg.height - char_height - 50
        
        # Add a subtle shadow
        shadow = Image.new('RGBA', (char_width, char_height), (0, 0, 0, 80))
        shadow_mask = mask.filter(ImageFilter.GaussianBlur(15))
        
        # Paste shadow first
        combined = bg.copy()
        combined.paste(shadow, (x_pos + 10, y_pos + 10), shadow_mask)
        
        # Then paste character
        combined.paste(char, (x_pos, y_pos), mask)
        
        return combined.convert('RGB')
    
    def cleanup(self):
        """No cleanup needed for API-based generation"""
        pass