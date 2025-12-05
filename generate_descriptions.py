import os
import glob
import json
import base64
import requests

API_KEY = "AIzaSyDiwDoQT5qWG_HzPt80HcSMiONmYjC-52M"
MODEL_NAME = "models/gemini-2.0-flash-lite"
IMAGE_DIR = "/home/bl515-01/post_pic/test_pic"
OUTPUT_FILE = "/home/bl515-01/post_pic/descriptions.json"

def get_image_bytes(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def generate_description(image_path):
    image_data = get_image_bytes(image_path)
    
    url = f"https://generativelanguage.googleapis.com/v1beta/{MODEL_NAME}:generateContent?key={API_KEY}"
    
    headers = {
        "Content-Type": "application/json"
    }
    
    data = {
        "contents": [{
            "parts": [
                {"text": "the style of the picture"},
                {
                    "inline_data": {
                        "mime_type": "image/jpeg",
                        "data": image_data
                    }
                }
            ]
        }]
    }
    
    try:
        response = requests.post(url, headers=headers, json=data)
        response.raise_for_status()
        result = response.json()
        return result['candidates'][0]['content']['parts'][0]['text'].strip()
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        if 'response' in locals():
             print(f"Response content: {response.text}")
        return None

def main():
    image_files = glob.glob(os.path.join(IMAGE_DIR, "*.jpg")) + \
                  glob.glob(os.path.join(IMAGE_DIR, "*.png")) + \
                  glob.glob(os.path.join(IMAGE_DIR, "*.jpeg"))
    
    results = {}
    
    print(f"Found {len(image_files)} images.")
    
    for image_file in image_files:
        filename = os.path.basename(image_file)
        print(f"Processing {filename}...")
        description = generate_description(image_file)
        
        if description:
            results[filename] = description
            
    with open(OUTPUT_FILE, "w", encoding='utf-8') as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
        
    print(f"Done! Descriptions saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
