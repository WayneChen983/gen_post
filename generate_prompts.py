import requests
import json
import re

API_KEY = "AIzaSyDiwDoQT5qWG_HzPt80HcSMiONmYjC-52M"
MODEL_NAME = "models/gemini-2.0-flash-lite" # Fallback to flash-lite as it's reliable
# If user insists on Pro, we can try models/gemini-1.5-pro or check availability, but flash-lite is safer for now.

def generate_content(prompt):
    url = f"https://generativelanguage.googleapis.com/v1beta/{MODEL_NAME}:generateContent?key={API_KEY}"
    headers = {"Content-Type": "application/json"}
    data = {
        "contents": [{"parts": [{"text": prompt}]}]
    }
    
    response = requests.post(url, headers=headers, json=data)
    if response.status_code != 200:
        print(f"Error: {response.text}")
        return None
    
    return response.json()['candidates'][0]['content']['parts'][0]['text']

def main():
    prompt = """
    You are a creative copywriter and AI art prompt engineer.
    
    Task 1: Write a short, catchy marketing copy (in Traditional Chinese) for a high-end food photography exhibition.
    
    Task 2: Generate 3 distinct English prompts for an AI image generator (Stable Diffusion).
    Each prompt MUST include the token "food_style" (this is the TOK).
    The prompts should describe delicious, high-quality food photography.
    
    Output format:
    Please output ONLY a JSON object with the following structure:
    {
        "marketing_copy": "...",
        "prompts": [
            "...",
            "...",
            "..."
        ]
    }
    """
    
    print("Generating prompts with Gemini...")
    result_text = generate_content(prompt)
    
    if result_text:
        # Clean up markdown code blocks if present
        result_text = re.sub(r'^```json\n', '', result_text)
        result_text = re.sub(r'\n```$', '', result_text)
        
        try:
            data = json.loads(result_text)
            with open("/home/bl515-01/post_pic/generated_prompts.json", "w", encoding="utf-8") as f:
                json.dump(data, f, indent=4, ensure_ascii=False)
            print("Prompts generated and saved to generated_prompts.json")
            print(json.dumps(data, indent=2, ensure_ascii=False))
        except json.JSONDecodeError:
            print("Failed to parse JSON response:")
            print(result_text)

if __name__ == "__main__":
    main()
