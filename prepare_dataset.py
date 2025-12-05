import os
import json
import shutil

SOURCE_IMG_DIR = "/home/bl515-01/post_pic/test_pic"
JSON_FILE = "/home/bl515-01/post_pic/descriptions.json"
DEST_ROOT = "/home/bl515-01/lora_training"
# Format: repeat_concept
# Using 10 repeats and 'food_style' as the concept trigger word (though we are training style, so maybe just 'style' or implicit)
# Let's use '10_food_style'
DEST_IMG_DIR = os.path.join(DEST_ROOT, "img", "10_food_style")
DEST_LOG_DIR = os.path.join(DEST_ROOT, "log")
DEST_MODEL_DIR = os.path.join(DEST_ROOT, "model")

def prepare_dataset():
    # Create directories
    os.makedirs(DEST_IMG_DIR, exist_ok=True)
    os.makedirs(DEST_LOG_DIR, exist_ok=True)
    os.makedirs(DEST_MODEL_DIR, exist_ok=True)

    # Load descriptions
    with open(JSON_FILE, 'r', encoding='utf-8') as f:
        descriptions = json.load(f)

    # Process files
    for filename, description in descriptions.items():
        src_path = os.path.join(SOURCE_IMG_DIR, filename)
        
        if not os.path.exists(src_path):
            print(f"Warning: Image {filename} not found at {src_path}")
            continue
            
        # Copy image
        dest_img_path = os.path.join(DEST_IMG_DIR, filename)
        shutil.copy2(src_path, dest_img_path)
        
        # Create caption file
        # Replace extension with .txt
        base_name = os.path.splitext(filename)[0]
        caption_path = os.path.join(DEST_IMG_DIR, f"{base_name}.txt")
        
        with open(caption_path, 'w', encoding='utf-8') as f:
            f.write(description)
            
    print(f"Dataset prepared at {DEST_IMG_DIR}")

if __name__ == "__main__":
    prepare_dataset()
