#!/usr/bin/env python3
"""
Standalone script for removing character background and merging with scene background.

This script can be used independently or integrated into a Django/LangChain pipeline.

Requirements:
    pip install pillow rembg

Usage:
    python remove_background_and_merge.py

Integration points for Django + LangChain:
    1. After character image generation (from AI model or API)
    2. After background image generation (from AI model or API)
    3. Before saving the final combined image to Django media folder
    
In Django views.py, you would typically:
    - Generate character_img using your image generator
    - Generate background_img using your image generator
    - Save both to temporary files
    - Call merge_character_with_background()
    - Save result to media folder for serving
"""

import os
from PIL import Image, ImageFilter
from rembg import remove
import numpy as np


def remove_character_background(character_image_path):
    """
    Remove background from character image using rembg.
    
    Args:
        character_image_path (str): Path to character image with background
        
    Returns:
        PIL.Image: Character image with transparent background (RGBA)
    """
    # Open the character image
    char_img = Image.open(character_image_path)
    
    # Remove background using rembg
    # The remove() function returns an image with transparent background
    char_no_bg = remove(char_img)
    
    # Ensure the result is in RGBA format
    if char_no_bg.mode != 'RGBA':
        char_no_bg = char_no_bg.convert('RGBA')
    
    return char_no_bg


def merge_character_with_background(
    character_image_path,
    background_image_path,
    output_image_path,
    position=(None, None),  # (x, y) coordinates or (None, None) for auto-center
    scale_factor=0.4,       # Scale character to 40% of background width
    add_shadow=True,        # Add drop shadow for realism
    edge_smoothing=True     # Smooth edges for better blending
):
    """
    Remove background from character and merge with background scene.
    
    This is the main function to integrate into your Django/LangChain pipeline.
    Call this after both images are generated but before serving to user.
    
    Args:
        character_image_path (str): Path to character image (with background to remove)
        background_image_path (str): Path to background/scene image
        output_image_path (str): Where to save the final merged image
        position (tuple): (x, y) coordinates for character placement, or (None, None) for auto
        scale_factor (float): Scale factor for character size (0.4 = 40% of bg width)
        add_shadow (bool): Whether to add drop shadow under character
        edge_smoothing (bool): Whether to apply edge smoothing for better blending
        
    Returns:
        str: Path to the saved output image
    """
    print(f"Loading background image from: {background_image_path}")
    background = Image.open(background_image_path).convert('RGBA')
    bg_width, bg_height = background.size
    
    print(f"Removing background from character image: {character_image_path}")
    character = remove_character_background(character_image_path)
    
    # Calculate new character dimensions based on scale factor
    new_char_width = int(bg_width * scale_factor)
    aspect_ratio = character.height / character.width
    new_char_height = int(new_char_width * aspect_ratio)
    
    print(f"Resizing character to {new_char_width}x{new_char_height}")
    character = character.resize((new_char_width, new_char_height), Image.Resampling.LANCZOS)
    
    # Determine position if not specified
    if position[0] is None or position[1] is None:
        # Auto-center horizontally, place near bottom vertically
        x = (bg_width - new_char_width) // 2
        y = bg_height - new_char_height - int(bg_height * 0.05)  # 5% margin from bottom
    else:
        x, y = position
    
    print(f"Positioning character at ({x}, {y})")
    
    # Create a new image for compositing
    final_image = background.copy()
    
    # Add shadow if requested
    if add_shadow:
        print("Adding drop shadow...")
        # Create shadow image
        shadow = Image.new('RGBA', (new_char_width, new_char_height), (0, 0, 0, 0))
        
        # Use character's alpha channel as shadow mask
        char_alpha = character.split()[3]  # Get alpha channel
        shadow.putalpha(char_alpha)
        
        # Fill shadow with semi-transparent black
        shadow_data = np.array(shadow)
        shadow_data[:, :, :3] = 0  # Set RGB to black
        shadow_data[:, :, 3] = (shadow_data[:, :, 3] * 0.4).astype(np.uint8)  # 40% opacity
        shadow = Image.fromarray(shadow_data)
        
        # Blur the shadow
        shadow = shadow.filter(ImageFilter.GaussianBlur(radius=8))
        
        # Paste shadow with offset
        shadow_offset = 8
        final_image.alpha_composite(shadow, (x + shadow_offset, y + shadow_offset))
    
    # Apply edge smoothing if requested
    if edge_smoothing:
        print("Applying edge smoothing...")
        # Get alpha channel and apply slight blur for softer edges
        char_alpha = character.split()[3]
        char_alpha = char_alpha.filter(ImageFilter.GaussianBlur(radius=1))
        character.putalpha(char_alpha)
    
    # Paste the character onto the background
    print("Compositing character onto background...")
    final_image.alpha_composite(character, (x, y))
    
    # Convert to RGB for saving as PNG (removes alpha channel for smaller file)
    # Keep as RGBA if you want to preserve transparency
    final_image = final_image.convert('RGB')
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_image_path), exist_ok=True)
    
    # Save the final image
    print(f"Saving final image to: {output_image_path}")
    final_image.save(output_image_path, 'PNG', quality=95)
    
    return output_image_path


# Example usage - can be used for testing or as a standalone script
if __name__ == "__main__":
    # Example file paths - replace with your actual paths
    character_image_path = "character_with_background.png"
    background_image_path = "scene_background.png"
    output_image_path = "final_merged_scene.png"
    
    # Example 1: Auto-position character
    merge_character_with_background(
        character_image_path=character_image_path,
        background_image_path=background_image_path,
        output_image_path=output_image_path,
        position=(None, None),  # Auto-center
        scale_factor=0.35,      # Character is 35% of background width
        add_shadow=True,
        edge_smoothing=True
    )
    
    # Example 2: Manual positioning
    # merge_character_with_background(
    #     character_image_path=character_image_path,
    #     background_image_path=background_image_path,
    #     output_image_path="manual_position_output.png",
    #     position=(200, 400),    # Place at specific coordinates
    #     scale_factor=0.5,       # Character is 50% of background width
    #     add_shadow=True,
    #     edge_smoothing=True
    # )
    
    print("Merge complete!")


# Django Integration Example:
"""
# In your Django views.py or image generation service:

from .remove_background_and_merge import merge_character_with_background

def generate_story_with_images(request):
    # ... your existing code ...
    
    # After generating both images:
    char_img_path = os.path.join(settings.MEDIA_ROOT, 'temp', f'char_{uuid.uuid4()}.png')
    bg_img_path = os.path.join(settings.MEDIA_ROOT, 'temp', f'bg_{uuid.uuid4()}.png')
    
    # Save generated images temporarily
    character_image.save(char_img_path)
    background_image.save(bg_img_path)
    
    # Merge with background removal
    output_path = os.path.join(settings.MEDIA_ROOT, 'outputs', f'scene_{uuid.uuid4()}.png')
    
    merge_character_with_background(
        character_image_path=char_img_path,
        background_image_path=bg_img_path,
        output_image_path=output_path,
        scale_factor=0.4,
        add_shadow=True
    )
    
    # Clean up temp files
    os.remove(char_img_path)
    os.remove(bg_img_path)
    
    # Return URL for the merged image
    return settings.MEDIA_URL + 'outputs/' + os.path.basename(output_path)
"""