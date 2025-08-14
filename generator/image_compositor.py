"""
Image compositor with background removal for character extraction
Uses rembg for background removal and Pillow for compositing
"""
import os
from PIL import Image, ImageFilter
import numpy as np

# Import rembg for background removal
try:
    from rembg import remove, new_session
    REMBG_AVAILABLE = True
except ImportError:
    print("rembg not installed. Install with: pip install rembg")
    REMBG_AVAILABLE = False

def remove_background_with_rembg(image):
    """Remove background using rembg"""
    if not REMBG_AVAILABLE:
        return image
    
    try:
        # Create a session for better performance on multiple images
        session = new_session('u2net')  # u2net is a good general-purpose model
        
        # Remove background
        output = remove(image, session=session)
        return output
    except Exception as e:
        print(f"Background removal failed: {e}")
        return image

def remove_background_simple(image):
    """Simple background removal using color detection (fallback)"""
    # Convert to RGBA
    if image.mode != 'RGBA':
        image = image.convert('RGBA')
    
    # Get image data
    data = np.array(image)
    
    # Simple background removal based on corners
    # Assume corners contain background color
    h, w = data.shape[:2]
    
    # Sample corner pixels
    corners = [
        data[0, 0],           # top-left
        data[0, w-1],         # top-right
        data[h-1, 0],         # bottom-left
        data[h-1, w-1]        # bottom-right
    ]
    
    # Find most common corner color (background)
    bg_color = np.mean(corners, axis=0).astype(int)
    
    # Create mask based on color similarity
    tolerance = 30  # Adjust for sensitivity
    diff = np.abs(data - bg_color)
    mask = np.all(diff < tolerance, axis=2)
    
    # Apply mask
    data[mask] = [0, 0, 0, 0]  # Make background transparent
    
    # Smooth edges
    result = Image.fromarray(data, 'RGBA')
    
    # Apply slight blur to alpha channel for smoother edges
    alpha = result.split()[3]
    alpha = alpha.filter(ImageFilter.GaussianBlur(1))
    result.putalpha(alpha)
    
    return result

def extract_character(character_image_path, method='auto'):
    """
    Extract character from image by removing background
    
    Args:
        character_image_path: Path to character image
        method: 'rembg', 'simple', or 'auto' (tries rembg first, falls back to simple)
    
    Returns:
        PIL Image with transparent background
    """
    # Load image
    char_img = Image.open(character_image_path)
    
    if method == 'auto':
        if REMBG_AVAILABLE:
            print("Using rembg for background removal...")
            result = remove_background_with_rembg(char_img)
        else:
            print("Using simple background removal...")
            result = remove_background_simple(char_img)
    elif method == 'rembg':
        result = remove_background_with_rembg(char_img)
    else:
        result = remove_background_simple(char_img)
    
    # Ensure RGBA
    if result.mode != 'RGBA':
        result = result.convert('RGBA')
    
    return result

def composite_character_on_background(
    character_image_path,
    background_image_path,
    output_image_path,
    position=(None, None),  # (x, y) or (None, None) for auto-center
    scale=0.4,  # Scale factor for character (0.4 = 40% of background width)
    shadow=True,  # Add shadow for realism
    edge_blur=True  # Blur edges for better blending
):
    """
    Composite character onto background with proper extraction and blending
    
    Args:
        character_image_path: Path to character image
        background_image_path: Path to background image
        output_image_path: Path to save final image
        position: (x, y) tuple for character placement, or (None, None) for auto
        scale: Scale factor for character relative to background width
        shadow: Whether to add drop shadow
        edge_blur: Whether to blur edges for better blending
    
    Returns:
        Path to output image
    """
    print("Loading images...")
    
    # Load background
    bg = Image.open(background_image_path).convert('RGBA')
    bg_width, bg_height = bg.size
    
    # Extract character (remove background)
    char = extract_character(character_image_path)
    
    # Calculate character size
    char_width = int(bg_width * scale)
    char_height = int(char.height * (char_width / char.width))
    
    # Resize character maintaining aspect ratio
    char = char.resize((char_width, char_height), Image.Resampling.LANCZOS)
    
    # Determine position
    if position[0] is None or position[1] is None:
        # Auto-position: center horizontally, bottom vertically with margin
        x = (bg_width - char_width) // 2
        y = bg_height - char_height - int(bg_height * 0.05)  # 5% margin from bottom
    else:
        x, y = position
    
    # Create final composite
    final = bg.copy()
    
    # Add shadow if requested
    if shadow:
        # Create shadow
        shadow_img = Image.new('RGBA', char.size, (0, 0, 0, 0))
        shadow_img.paste((0, 0, 0, 100), mask=char.split()[3])  # Use alpha as mask
        
        # Blur shadow
        shadow_img = shadow_img.filter(ImageFilter.GaussianBlur(10))
        
        # Offset shadow
        shadow_x = x + 10
        shadow_y = y + 10
        
        # Paste shadow
        final.alpha_composite(shadow_img, (shadow_x, shadow_y))
    
    # Apply edge blur if requested
    if edge_blur:
        # Get alpha channel
        alpha = char.split()[3]
        
        # Create slightly blurred version of alpha for softer edges
        alpha_blurred = alpha.filter(ImageFilter.GaussianBlur(1))
        
        # Apply blurred alpha
        char.putalpha(alpha_blurred)
    
    # Paste character
    final.alpha_composite(char, (x, y))
    
    # Convert to RGB for saving as JPG (optional, keep RGBA for PNG)
    # final = final.convert('RGB')
    
    # Save
    os.makedirs(os.path.dirname(output_image_path), exist_ok=True)
    final.save(output_image_path, 'PNG')
    print(f"Saved composite image to: {output_image_path}")
    
    return output_image_path

def batch_composite(character_images, background_images, output_dir, **kwargs):
    """
    Process multiple character-background pairs
    
    Args:
        character_images: List of character image paths
        background_images: List of background image paths
        output_dir: Directory to save outputs
        **kwargs: Additional arguments for composite_character_on_background
    
    Returns:
        List of output paths
    """
    outputs = []
    
    for i, (char_path, bg_path) in enumerate(zip(character_images, background_images)):
        output_path = os.path.join(output_dir, f"composite_{i:03d}.png")
        result = composite_character_on_background(
            char_path, 
            bg_path, 
            output_path,
            **kwargs
        )
        outputs.append(result)
    
    return outputs

# Example usage
if __name__ == "__main__":
    # Example paths
    char_img = "character.png"
    bg_img = "background.png"
    output = "final_composite.png"
    
    # Create composite with auto-positioning
    composite_character_on_background(
        char_img,
        bg_img,
        output,
        position=(None, None),  # Auto-center
        scale=0.35,  # Character is 35% of background width
        shadow=True,
        edge_blur=True
    )
    
    # Or with manual positioning
    # composite_character_on_background(
    #     char_img,
    #     bg_img,
    #     output,
    #     position=(200, 300),  # Specific x, y coordinates
    #     scale=0.5,
    #     shadow=True,
    #     edge_blur=True
    # )