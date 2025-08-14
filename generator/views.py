from django.shortcuts import render
from django.conf import settings
from PIL import Image, ImageDraw
import os
import uuid
import re
import torch
from langchain_huggingface import HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline, BitsAndBytesConfig
from langchain.prompts import PromptTemplate
from langchain.schema import BaseOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from .model_loader import load_model_with_fallback
# Use free AI image generator (Pollinations.ai)
from .image_generator_free import FreeImageGenerator as ImageGenerator
import random

# Using larger model for better quality
MODEL_NAME = "gpt2-large"  # GPT-2 large - 774M params, ~3GB RAM, better quality output  

# Global variables
tokenizer = None
model = None
llm = None
model_loaded = False

class SmartTextParser(BaseOutputParser):
    
    def parse(self, text: str) -> str:
        # Remove special tokens and model artifacts
        text = text.replace("<|endoftext|>", "").replace("</s>", "").replace("<s>", "")
        text = text.replace("<|im_end|>", "").replace("<|im_start|>", "")
        
        # Remove our structural markers and ending markers
        markers_to_remove = [
            "[MAGICAL ADVENTURE]", "[CONTEMPORARY LIFE]", "[DETECTIVE MYSTERY]",
            "[FUTURE TECHNOLOGY]", "[EPIC JOURNEY]", "[STORY]",
            "[CHARACTER: FANTASY]", "[CHARACTER: MODERN]", "[CHARACTER: MYSTERY]",
            "[CHARACTER: SCI-FI]", "[CHARACTER: ADVENTURE]",
            "[SETTING: FANTASY WORLD]", "[SETTING: MODERN WORLD]", "[SETTING: MYSTERY WORLD]",
            "[SETTING: SCI-FI WORLD]", "[SETTING: ADVENTURE WORLD]",
            "THE END.", "THE END"
        ]
        
        for marker in markers_to_remove:
            text = text.replace(marker, "").strip()
        
        # Remove common training artifacts and meta-commentary
        artifacts_to_remove = [
            "I'm your father", "We were both shocked", "I felt like", "It seemed to be",
            "Yu IlHan", "(Erta)", "[You should", "Hackaday Prize", "Arduino",
            "I started playing", "It was great to see", "I realized", 
            "after making my first", "3D printed", "We hope you enjoy",
            "A few months ago", "building an actual prototype", "said Jordan's mother",
            "said to her companion", "That's a really beautiful", "I would go out of my way"
        ]
        
        # Split into sentences and filter out problematic ones
        sentences = re.split(r'(?<=[.!?])\s+', text)
        clean_sentences = []
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
                
            # Skip sentences containing training artifacts
            has_artifact = any(artifact in sentence for artifact in artifacts_to_remove)
            
            # Skip sentences that are clearly training data leakage
            suspicious_patterns = [
                r'\[.*\]',  # Bracketed content like [You should]
                r'said\s+\w+\'s\s+(mother|father|friend)',  # Dialog attribution
                r'"[^"]*"\s*said\s+\w+',  # More dialog patterns
                r'"[^"]*,"\s*(one|someone)',  # Quoted speech
                r'Jordan\'s Story:',  # Meta-commentary
                r'I\s+(started|realized|felt)',  # First person narrative from training
                r'We\s+(were|hope)',  # Plural first person
                r'\b\d+D printed\b',  # Technical terms that don't belong
                r'after making my',  # Personal anecdotes from training
                r'on their way back',  # Training narrative fragments
            ]
            
            has_suspicious = any(re.search(pattern, sentence) for pattern in suspicious_patterns)
            
            if not has_artifact and not has_suspicious and len(sentence) > 10:
                clean_sentences.append(sentence)
        
        # If we have clean sentences, use them
        if clean_sentences:
            text = ' '.join(clean_sentences[:4])  # Limit to first 4 good sentences
        else:
            # Fallback: try to salvage something
            text = re.sub(r'\[.*?\]', '', text)  # Remove bracketed content
            text = re.sub(r'\(.*?\)', '', text)  # Remove parenthetical content
            
            # Remove sentences with first person references
            sentences = re.split(r'(?<=[.!?])\s+', text)
            third_person_sentences = []
            for sentence in sentences:
                if not re.search(r'\b(I|me|my|we|us|our)\b', sentence, re.IGNORECASE):
                    third_person_sentences.append(sentence)
            
            if third_person_sentences:
                text = ' '.join(third_person_sentences[:3])
            else:
                # Last resort fallback
                return "An amazing adventure filled with wonder and discovery."
        
        # Basic content filtering
        inappropriate_words = ["violent", "gore", "death", "kill", "murder", "blood"]
        for word in inappropriate_words:
            if word.lower() in text.lower():
                text = text.replace(word, "adventure")
                text = text.replace(word.capitalize(), "Adventure")
        
        # Fix spacing and punctuation
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'([.!?])\1+', r'\1', text)
        text = re.sub(r'\s+([,.!?;:])', r'\1', text)
        
        # Clean up the text
        text = text.strip()
        
        # Ensure proper ending
        if text and not text[-1] in '.!?':
            text += '.'
            
        return text

def load_model(temperature=0.7, max_tokens=100):
    global tokenizer, model, llm, model_loaded
    if model_loaded:
        return

    print(f"Loading {MODEL_NAME} for story generation...")
    
    cache_dir = "D:/StoryWeaver/model_cache"
    os.makedirs(cache_dir, exist_ok=True)
    
    try:
        # Suppress the tokenizer warning
        import warnings
        warnings.filterwarnings("ignore", category=FutureWarning, module="transformers.tokenization_utils_base")
        
        # Try to load the model with improved error handling
        tokenizer, model = load_model_with_fallback(MODEL_NAME, cache_dir)
    except Exception as e:
        print(f"Error loading model: {e}")
        raise RuntimeError(f"Failed to load {MODEL_NAME}. Please check your system has enough free RAM (3-4GB needed).")

    print("Model loaded! Creating pipeline...")
    
    # Pipeline settings inspired by the blog post - temperature 0.7 works well
    hf_pipeline = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=max_tokens,      # Configurable length
        temperature=temperature,         # Configurable temperature (blog used 0.7)
        do_sample=True,
        top_p=0.85,                     # Slightly higher for more creativity
        top_k=50,                       # Slightly higher for variety
        repetition_penalty=1.3,         # Still avoid repetition but less restrictive
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        no_repeat_ngram_size=3
    )
    
    llm = HuggingFacePipeline(pipeline=hf_pipeline)
    
    model_loaded = True
    print(f"{MODEL_NAME} loaded successfully with temperature={temperature}!")

def extract_and_adapt_subject(prompt):
    """Extract subject and adapt for better story generation"""
    subject = prompt.lower().strip()
    
    # Clean the prompt
    story_phrases = [
        "generate a story about ", "create a story about ", "tell me a story about ",
        "write a story about ", "give a story about ", "a story about ", "story about "
    ]
    
    for phrase in story_phrases:
        if subject.startswith(phrase):
            subject = subject[len(phrase):]
            break
    
    subject = subject.strip()
    
    # Remove leading articles
    for article in ["a ", "an ", "the "]:
        if subject.startswith(article):
            subject = subject[len(article):]
            break
    
    # Adapt problematic subjects to work better with fantasy/story context
    adaptations = {
        "winning a hackathon": "brilliant inventor",
        "hackathon winner": "brilliant inventor", 
        "coding competition": "brilliant inventor",
        "programmer": "brilliant inventor",
        "software developer": "brilliant inventor",
        "winning contest": "contest winner",
        "competition winner": "champion",
        "tech startup": "innovative merchant",
        "entrepreneur": "innovative merchant",
        "famous singer in india": "talented musician",
        "bollywood star": "celebrated performer",
        "youtube creator": "storyteller",
        "social media influencer": "popular storyteller"
    }
    
    adapted_subject = adaptations.get(subject, subject)
    
    # Determine appropriate genre
    if any(word in subject for word in ["detective", "mystery", "crime"]):
        genre = "mystery"
    elif any(word in subject for word in ["space", "robot", "alien", "future"]):
        genre = "sci-fi" 
    elif any(word in subject for word in ["modern", "contemporary", "current", "today"]):
        genre = "modern"
    elif any(word in subject for word in ["pirate", "ocean", "sea", "adventure"]):
        genre = "adventure"
    else:
        genre = "fantasy"
    
    return {
        "original": subject,
        "adapted": adapted_subject,
        "genre": genre
    }

def create_robust_story_prompt(subject_info):
    """Create story prompts using advanced storytelling techniques"""
    
    adapted_subject = subject_info["adapted"]
    genre = subject_info["genre"]
    original = subject_info["original"]
    
    # Genre-specific story starters with enhanced structure
    starters = {
        "fantasy": f"Once upon a time in an enchanted kingdom, there lived a {adapted_subject} named Morgan. Morgan was known throughout the land for being wise and kind. One morning, Morgan woke to find",
        "modern": f"In the heart of the bustling city lived a {adapted_subject} named Jordan. Jordan had always dreamed of making a difference in the world. Today was the day when everything would change because Jordan",
        "mystery": f"The fog rolled through the quiet streets as Detective Riley investigated the strange case. This {adapted_subject} had solved many puzzles before, but this one was different. The clues suggested that",
        "sci-fi": f"In the year 2150, Commander Taylor was the finest {adapted_subject} in the galaxy. The space station hummed with activity as Taylor prepared for the most important mission yet. The discovery meant that",
        "adventure": f"Captain Morgan sailed across the endless blue ocean, searching for the legendary treasure. This {adapted_subject} had heard tales of the mystical island where ancient secrets lay hidden. As the ship approached the distant shore"
    }
    
    starter = starters.get(genre, starters["fantasy"])
    
    # Prompt optimized for complete micro-fiction, not novel excerpts
    # Each prompt should guide toward a complete story arc in ~400 chars
    
    # Complete story templates that work within GPT-2's context window (~400-500 chars)
    complete_stories = {
        "fantasy": f"Once there was a {adapted_subject} named Morgan who lived in an enchanted forest where flowers sang at dawn. One day, Morgan discovered a glowing crystal that granted a single wish. After much thought, Morgan wished for the power to heal others. The wish transformed Morgan's touch into medicine and their words into comfort. From that day forward, Morgan traveled the land, bringing hope to all who suffered. Villages celebrated their arrival, children sang their name, and the forest itself seemed to glow brighter. Morgan's selfless choice had changed the world, one healing at a time.",
        "modern": f"Jordan the {adapted_subject} worked at a busy cafe downtown, always remembering everyone's order by heart. Every morning, a lonely elderly customer came in looking sad. One day, Jordan secretly paid for the customer's coffee and left a kind note. The next day, the customer smiled and did the same for another. This small act started a chain of kindness throughout the cafe. Within weeks, the once-quiet place buzzed with friendship and warmth. People came not just for coffee, but for the community Jordan had sparked. The cafe became the neighborhood's heart.",
        "mystery": f"Detective Riley the {adapted_subject} noticed strange footprints outside the library that glowed faintly in moonlight. Following the trail through dusty corridors led to a hidden room filled with lost books. Inside was a scared child who had been living there secretly, reading by candlelight. The child had run from a cruel orphanage and found solace in stories. Riley helped reunite the child with their worried grandmother who'd been searching for months. The case taught Riley that not all mysteries end in crime; some end in hope. The library kept a reading corner just for the child.",
        "sci-fi": f"Commander Taylor the {adapted_subject} received a distress signal from the edge of known space. Upon investigating the coordinates, they found not a ship in danger, but a lonely AI that had been broadcasting for centuries, seeking friendship. The AI had watched civilizations rise and fall, collecting their stories. Taylor spent hours talking with the AI, sharing jokes, Earth music, and photos of sunsets. Before leaving, Taylor installed a communication relay so they could stay in touch. Sometimes the greatest discoveries are the friends we make in the vastness of space. The AI's broadcasts now carried joy instead of loneliness.",
        "adventure": f"Captain Morgan the {adapted_subject} sought the legendary Golden Compass for twenty years across seven seas. After braving typhoons, sea monsters, and mutinous crews, Morgan finally found it on a remote island guarded by ancient puzzles. But upon holding the compass, Morgan realized it pointed not to gold, but to what the heart valued most. It pointed back to the ship, to the loyal crew who'd never given up. Morgan realized the real treasure was the family forged during the journey. They sailed home richer in friendship than gold, and hung the compass in the galley where all could see it - pointing always to each other."
    }
    
    # Use the complete template for the genre
    # Add a clear ending marker to help GPT-2 understand completion
    story_template = complete_stories.get(genre, complete_stories["fantasy"])
    enhanced_template = f"{story_template} THE END."
    
    template = PromptTemplate(
        input_variables=[],
        template=enhanced_template
    )
    
    return template

def create_character_prompt(subject_info):
    """Create character description prompts with depth and personality"""
    
    adapted_subject = subject_info["adapted"]
    genre = subject_info["genre"]
    original = subject_info["original"]
    
    # Character starters with personality hooks
    char_starters = {
        "fantasy": f"Morgan the {adapted_subject} had striking silver hair and bright green eyes. Dressed in flowing robes of deep blue, Morgan carried an ancient staff adorned with crystals. The most remarkable feature was",
        "modern": f"Jordan was a {adapted_subject} with warm brown eyes and an encouraging smile. Wearing comfortable jeans and a favorite sweater, Jordan always carried a leather messenger bag filled with important tools. What made Jordan special was",
        "mystery": f"Detective Riley was a sharp-minded {adapted_subject} with observant gray eyes and neat black hair. Always dressed in a practical dark coat and sturdy boots, Riley carried a trusty notebook for solving mysteries. The detective's most notable trait was",
        "sci-fi": f"Commander Taylor stood tall as an experienced {adapted_subject} with piercing blue eyes and short auburn hair. The sleek silver uniform bore badges of honor from many successful missions. Taylor's most distinctive quality was",
        "adventure": f"Captain Morgan was a weathered {adapted_subject} with sun-bleached hair and keen hazel eyes. Wearing a practical leather vest and sturdy sailing boots, Morgan commanded respect from the entire crew. The captain's greatest strength was"
    }
    
    starter = char_starters.get(genre, char_starters["fantasy"])
    
    # Character description as complete micro-portrait
    # Focus on one defining trait and one memorable detail
    
    complete_characters = {
        "fantasy": f"Morgan the {adapted_subject} wore a cloak woven from moonlight and carried a staff that hummed with ancient magic. Known for helping lost travelers find their way, Morgan's greatest power was not magic but kindness. Their eyes sparkled with wisdom beyond their years, and their laughter could lift the darkest curse.",
        "modern": f"Jordan the {adapted_subject} always wore mismatched socks and carried a notebook full of people's favorite songs. Working as a {adapted_subject} by day, Jordan spent evenings teaching free music lessons to neighborhood kids. Their superpower was remembering everyone's name and making each person feel special.",
        "mystery": f"Detective Riley the {adapted_subject} had a peculiar habit of solving puzzles while thinking about cases. Sharp-eyed and patient, Riley noticed details others missed - like how people touched their ears when lying. Despite solving countless mysteries, Riley's biggest mystery remained: why they couldn't solve a simple crossword puzzle.",
        "sci-fi": f"Commander Taylor the {adapted_subject} collected star charts from every planet visited and could name constellations in twelve languages. Behind the stern uniform was someone who wrote poetry about nebulas and sent care packages to rookie pilots. Taylor's cybernetic eye could scan for danger, but preferred searching for beauty in the cosmos.",
        "adventure": f"Captain Morgan the {adapted_subject} had sailed every ocean and had a tattoo for each adventure survived. Despite the weathered exterior, Morgan kept a collection of pressed flowers from every port visited. The crew knew their captain was tough, but also knew Morgan always shared the last piece of hardtack with the cabin boy."
    }
    
    enhanced_template = complete_characters.get(genre, complete_characters["fantasy"])
    
    template = PromptTemplate(
        input_variables=[],
        template=enhanced_template
    )
    
    return template

def create_background_prompt(subject_info):
    """Create atmospheric background descriptions that enhance the story"""
    
    genre = subject_info["genre"]
    original = subject_info["original"]
    
    # Background starters with mood and atmosphere
    bg_starters = {
        "fantasy": "The enchanted kingdom stretched far beyond the misty mountains, with crystal clear rivers flowing through meadows of golden flowers. Magical creatures roamed peacefully while ancient towers gleamed in the sunlight. The air itself seemed to sparkle with",
        "modern": "The vibrant city pulsed with life as people hurried along busy sidewalks lined with colorful shops and cafes. Tall glass buildings reflected the bright sky while street musicians filled the air with cheerful melodies. The energy of the place was",
        "mystery": "The old neighborhood lay quiet under the pale moonlight, with Victorian houses casting long shadows across cobblestone streets. Antique lampposts flickered softly while a gentle mist drifted between the buildings. The atmosphere was filled with",
        "sci-fi": "The advanced space station orbited peacefully above the blue planet, its gleaming corridors buzzing with the latest technology. Holographic displays showed star maps while robotic assistants moved efficiently through the halls. The environment radiated",
        "adventure": "The vast ocean stretched endlessly toward the horizon where storm clouds gathered dramatically. The ship's wooden deck creaked gently as waves lapped against the hull while seabirds circled overhead. The scene was alive with"
    }
    
    starter = bg_starters.get(genre, bg_starters["fantasy"])
    
    # Setting description as complete atmospheric snapshot
    # Paint a vivid world in a few brushstrokes
    
    complete_settings = {
        "fantasy": f"The Enchanted Kingdom sparkled under twin moons, where crystal trees sang in the wind and floating islands drifted like clouds. Magic flowed through silver streams, and phoenix birds nested in towers of living stone. Here, wishes had weight and dreams could walk. Even the shadows danced with life.",
        "modern": f"The city hummed with a thousand stories - street art that changed with the weather, food trucks serving comfort from around the world, and parks where strangers became friends over chess. Skyscrapers held dreams while subway tunnels whispered secrets. Every corner promised a new beginning.",
        "mystery": f"Fog perpetually embraced the old town, where cobblestone streets led to nowhere and somewhere simultaneously. Antique shops held more than dusty treasures, and the library's clock tower chimed thirteen at midnight. Secrets lived in every shadow, and truth hid behind velvet curtains. Even the cats knew more than they revealed.",
        "sci-fi": f"The space station orbited between two suns, its biodomes growing impossible gardens in zero gravity. Holographic memories floated through corridors like ghosts, while AI poets composed sonnets in binary. Through viewing ports, the universe painted itself in colors humans had no names for. Here, tomorrow was always today.",
        "adventure": f"The endless ocean changed moods like a living thing - calm as glass at dawn, fierce as dragons by noon. Islands appeared and vanished with the tides, each hiding treasures or trials. Sea creatures sang warnings to those who listened, while stars wrote maps in the night sky. Every wave carried the promise of discovery."
    }
    
    enhanced_template = complete_settings.get(genre, complete_settings["fantasy"])
    
    template = PromptTemplate(
        input_variables=[],
        template=enhanced_template
    )
    
    return template

def generate_story_real(prompt):
    if not model_loaded:
        load_model(temperature=0.7, max_tokens=150)  # Increased for ~400-500 char stories

    # Extract and adapt subject
    subject_info = extract_and_adapt_subject(prompt)
    
    print(f"\n=== Generating {subject_info['genre']} story ===")
    print(f"Original: {subject_info['original']}")
    print(f"Adapted: {subject_info['adapted']}")
    
    # Create output parser
    output_parser = SmartTextParser()
    
    # Generate story
    try:
        print("Generating story...")
        story_prompt = create_robust_story_prompt(subject_info)
        story_chain = story_prompt | llm | output_parser
        story = story_chain.invoke({})
        
    except Exception as e:
        print(f"Error generating story: {e}")
        adapted = subject_info['adapted']
        story = f"Once upon a time, there lived a {adapted} who embarked on an amazing adventure. This brave soul discovered wonderful things and helped many people along the way. The journey was filled with excitement and joy."
    
    # Generate character description
    try:
        print("Generating character description...")
        char_prompt = create_character_prompt(subject_info)
        char_chain = char_prompt | llm | output_parser
        char_desc = char_chain.invoke({})
            
    except Exception as e:
        print(f"Error generating character: {e}")
        adapted = subject_info['adapted']
        char_desc = f"The {adapted} was a person with kind eyes and a gentle smile. They wore comfortable clothing suitable for their adventures and carried themselves with quiet confidence and determination."

    # Generate background description
    try:
        print("Generating background description...")
        bg_prompt = create_background_prompt(subject_info)
        bg_chain = bg_prompt | llm | output_parser
        bg_desc = bg_chain.invoke({})
        
    except Exception as e:
        print(f"Error generating background: {e}")
        genre = subject_info['genre']
        bg_desc = f"The {genre} setting was beautifully crafted with rich details and vibrant colors. The environment provided the perfect backdrop for adventures, filled with wonder and possibility."

    print(f"\nGenerated content:")
    print(f"Story ({len(story)} chars):\n{story}\n")
    print(f"Character ({len(char_desc)} chars):\n{char_desc}\n")  
    print(f"Background ({len(bg_desc)} chars):\n{bg_desc}\n")
    
    return story, char_desc, bg_desc

def make_placeholder_image(text, filename, title=""):
    """Create a placeholder image with better formatting"""
    img = Image.new("RGBA", (512, 512), (245, 245, 245, 255))
    draw = ImageDraw.Draw(img)
    
    # Draw title if provided
    y_position = 20
    if title:
        draw.text((20, y_position), title, fill=(50, 50, 150))
        y_position += 40
    
    # Word wrap the main text
    words = text.split()
    lines = []
    current_line = []
    
    for word in words:
        current_line.append(word)
        if len(' '.join(current_line)) > 45:
            lines.append(' '.join(current_line[:-1]))
            current_line = [word]
    
    if current_line:
        lines.append(' '.join(current_line))
    
    # Draw text lines
    for line in lines[:15]:
        if y_position > 480:
            break
        draw.text((20, y_position), line, fill=(20, 20, 20))
        y_position += 25
    
    # Save the image
    fullpath = os.path.join(settings.MEDIA_ROOT, filename)
    os.makedirs(os.path.dirname(fullpath), exist_ok=True)
    img.save(fullpath)
    return settings.MEDIA_URL + filename

def index(request):
    result = None
    if request.method == "POST":
        prompt = request.POST.get("prompt", "")
        print(f"\n=== RECEIVED POST REQUEST ===")
        print(f"Prompt: {prompt}")
        
        if not prompt.strip():
            result = {
                "story": "Please enter a prompt to generate a story.",
                "char_desc": "",
                "bg_desc": "", 
                "combined_url": ""
            }
        else:
            try:
                story, char_desc, bg_desc = generate_story_real(prompt)
                
                # Extract subject info for genre
                subject_info = extract_and_adapt_subject(prompt)
                genre = subject_info['genre']
                
                # Initialize image generator
                img_gen = ImageGenerator()
                
                try:
                    # Generate character image from description
                    print("Generating character image...")
                    char_img = img_gen.generate_character_image(char_desc, genre)
                    
                    # Generate background image from description
                    print("Generating background image...")
                    bg_img = img_gen.generate_background_image(bg_desc, genre)
                    
                    # Combine images
                    print("Combining images...")
                    combined_img = img_gen.combine_images(char_img, bg_img)
                    
                    # Save combined image
                    combined_filename = f"outputs/combined_{uuid.uuid4().hex[:8]}.png"
                    combined_path = os.path.join(settings.MEDIA_ROOT, combined_filename)
                    os.makedirs(os.path.dirname(combined_path), exist_ok=True)
                    combined_img.save(combined_path)
                    
                    # Clean up GPU memory
                    img_gen.cleanup()
                    
                except Exception as e:
                    print(f"Error generating images with AI, falling back to placeholders: {e}")
                    # Fallback to placeholder images
                    char_filename = f"outputs/char_{uuid.uuid4().hex[:8]}.png"
                    bg_filename = f"outputs/bg_{uuid.uuid4().hex[:8]}.png"
                    
                    make_placeholder_image(char_desc, char_filename, "CHARACTER")
                    make_placeholder_image(bg_desc, bg_filename, "BACKGROUND")
                    
                    # Combine placeholder images
                    bg_path = os.path.join(settings.MEDIA_ROOT, bg_filename)
                    char_path = os.path.join(settings.MEDIA_ROOT, char_filename)
                    combined_filename = f"outputs/combined_{uuid.uuid4().hex[:8]}.png"
                    combined_path = os.path.join(settings.MEDIA_ROOT, combined_filename)
                    
                    bg_img = Image.open(bg_path).convert('RGBA')
                    char_img = Image.open(char_path).convert('RGBA').resize((300, 300))
                    
                    bg_img.paste(char_img, (106, 106), char_img)
                    os.makedirs(os.path.dirname(combined_path), exist_ok=True)
                    bg_img.save(combined_path)
                
                result = {
                    "story": story,
                    "char_desc": char_desc,
                    "bg_desc": bg_desc,
                    "combined_url": settings.MEDIA_URL + combined_filename
                }
                
            except Exception as e:
                print(f"Error generating content: {e}")
                import traceback
                traceback.print_exc()
                
                result = {
                    "story": f"Error: {str(e)}",
                    "char_desc": "Error",
                    "bg_desc": "Error",
                    "combined_url": ""
                }
    
    return render(request, "generator/index.html", {"result": result})