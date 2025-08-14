import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from pathlib import Path


def load_model_with_fallback(model_name="gpt2-large", cache_dir="D:/StoryWeaver/model_cache"):
    """Load model from cache"""
    
    os.makedirs(cache_dir, exist_ok=True)
    
    # Check if model already exists in cache
    model_files_exist = check_model_cache(model_name, cache_dir)
    
    if not model_files_exist:
        print(f"Model '{model_name}' not found in cache. Will download automatically...")
        os.environ['TRANSFORMERS_OFFLINE'] = '0'
    else:
        print(f"Loading {model_name} from cache...")
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_name, 
            cache_dir=cache_dir,
            local_files_only=model_files_exist
        )
        
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        # Simple loading for GPT-2 and similar models
        print(f"Loading {model_name} model...")
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {device}")
        
        # Load model - GPT-2 large is about 1.5GB
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            cache_dir=cache_dir,
            torch_dtype=torch.float32,  # Use float32 for stability
            low_cpu_mem_usage=True,
            local_files_only=model_files_exist
        )
        
        # Don't move to GPU if using CPU (causes issues on low RAM)
        if device == "cuda":
            try:
                model = model.to(device)
            except Exception as e:
                print(f"Failed to move to GPU: {e}. Using CPU instead.")
                device = "cpu"
                
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Possible solutions:")
        print("1. Close other applications to free RAM")
        print("2. Check if model files are corrupted")
        print("3. Try deleting cache and re-downloading")
        raise
    
    print("Model loaded successfully!")
    return tokenizer, model

def check_model_cache(model_name, cache_dir):
    """Check if model files already exist in cache"""
    # Check for key model files that indicate a complete download
    model_id = model_name.replace('/', '--')
    model_path = Path(cache_dir) / f"models--{model_id}"
    
    if model_path.exists():
        # Check for essential files
        essential_files = ['config.json', 'tokenizer_config.json']
        for file in essential_files:
            if not any(model_path.rglob(file)):
                return False
        
        # Check for model weights
        if list(model_path.rglob('*.safetensors')) or list(model_path.rglob('*.bin')):
            print(f"Model {model_name} found in cache at {model_path}")
            return True
    
    return False


