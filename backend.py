import os
import glob
import json
import base64
import shutil
import subprocess
import time
import random
import urllib.request
import urllib.error
import zipfile
import requests

# Configuration
API_KEY = "AIzaSyDiwDoQT5qWG_HzPt80HcSMiONmYjC-52M"
GEMINI_MODEL = "models/gemini-2.0-flash-lite"
COMFY_SERVER = "127.0.0.1:8188"
BASE_MODEL_PATH = "/home/bl515-01/models/v1-5-pruned-emaonly.safetensors"
SD_SCRIPTS_DIR = "/home/bl515-01/sd-scripts"

def unzip_file(zip_path, extract_to):
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)
    return extract_to

def get_image_bytes(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def generate_caption_gemini(image_path):
    image_data = get_image_bytes(image_path)
    url = f"https://generativelanguage.googleapis.com/v1beta/{GEMINI_MODEL}:generateContent?key={API_KEY}"
    headers = {"Content-Type": "application/json"}
    data = {
        "contents": [{
            "parts": [
                {"text": "the style of the picture"},
                {"inline_data": {"mime_type": "image/jpeg", "data": image_data}}
            ]
        }]
    }
    try:
        response = requests.post(url, headers=headers, json=data)
        if response.status_code == 200:
            return response.json()['candidates'][0]['content']['parts'][0]['text'].strip()
    except Exception as e:
        print(f"Caption error: {e}")
    return "style of food"

def prepare_dataset(source_dir, training_root, concept_name="food_style"):
    img_dir = os.path.join(training_root, "img", f"10_{concept_name}")
    model_dir = os.path.join(training_root, "model")
    log_dir = os.path.join(training_root, "log")
    
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    
    # Recursively find all image files
    image_files = []
    for ext in ['jpg', 'JPG', 'jpeg', 'JPEG', 'png', 'PNG']:
        image_files.extend(glob.glob(os.path.join(source_dir, f"**/*.{ext}"), recursive=True))
    
    print(f"Found {len(image_files)} images to process")
    
    # Try to load existing descriptions
    descriptions = {}
    json_path = os.path.join(source_dir, "descriptions.json")
    if os.path.exists(json_path):
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                descriptions = json.load(f)
            print(f"Loaded {len(descriptions)} descriptions from JSON")
        except Exception as e:
            print(f"Error loading descriptions.json: {e}")

    for img_path in image_files:
        filename = os.path.basename(img_path)
        dest_path = os.path.join(img_dir, filename)
        shutil.copy2(img_path, dest_path)
        
        # Check if we have a pre-generated caption
        caption = descriptions.get(filename)
        
        # Fallback to Gemini if not found
        if not caption:
             print(f"Generating caption for {filename}...")
             caption = generate_caption_gemini(img_path)
        
        txt_path = os.path.splitext(dest_path)[0] + ".txt"
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(caption)
        print(f"Processed {filename}")
            
    return training_root, img_dir, model_dir

def train_lora(training_root, output_name="custom_lora"):
    train_script = os.path.join(SD_SCRIPTS_DIR, "train_network.py")
    img_dir = os.path.join(training_root, "img")
    output_dir = os.path.join(training_root, "model")
    
    cmd = [
        "accelerate", "launch", "--num_cpu_threads_per_process=2",
        train_script,
        f"--pretrained_model_name_or_path={BASE_MODEL_PATH}",
        f"--train_data_dir={img_dir}",
        f"--output_dir={output_dir}",
        f"--output_name={output_name}",
        "--resolution=512,512",
        "--train_batch_size=1",
        "--max_train_epochs=5",
        "--save_every_n_epochs=5",
        "--network_module=networks.lora",
        "--network_dim=32",
        "--network_alpha=16",
        "--learning_rate=1e-4",
        "--text_encoder_lr=5e-5",
        "--unet_lr=1e-4",
        "--lr_scheduler=cosine_with_restarts",
        "--lr_warmup_steps=100",
        "--mixed_precision=fp16",
        "--save_precision=fp16",
        "--optimizer_type=AdamW",
        "--cache_latents",
        "--gradient_checkpointing"
    ]
    
    print("Starting training...")
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    # Print output regardless of success/failure
    print("=== Training Output ===")
    print(result.stdout)
    if result.stderr:
        print("=== Training Errors ===")
        print(result.stderr)
    
    if result.returncode != 0:
        raise RuntimeError(f"Training failed with exit code {result.returncode}\nSTDERR: {result.stderr}")
    
    # Verify the file was created
    output_path = os.path.join(output_dir, f"{output_name}.safetensors")
    if not os.path.exists(output_path):
        raise RuntimeError(f"Training appeared to succeed but output file not found at {output_path}")
    
    print(f"LoRA successfully created at {output_path}")
    return output_path

def generate_marketing_content(theme, count, length):
    prompt = f"""
    You are a creative director.
    Theme: {theme}
    
    Task 1: Write {length} marketing copy (Traditional Chinese) for this theme.
    Task 2: Generate {count} distinct English prompts for Stable Diffusion. 
    Each prompt MUST include the token "food_style".
    
    Output JSON only:
    {{
        "marketing_copy": "...",
        "prompts": ["...", "..."]
    }}
    """
    
    url = f"https://generativelanguage.googleapis.com/v1beta/{GEMINI_MODEL}:generateContent?key={API_KEY}"
    headers = {"Content-Type": "application/json"}
    data = {"contents": [{"parts": [{"text": prompt}]}]}
    
    try:
        response = requests.post(url, headers=headers, json=data)
        text = response.json()['candidates'][0]['content']['parts'][0]['text']
        # Clean markdown
        text = text.replace("```json", "").replace("```", "")
        return json.loads(text)
    except Exception as e:
        print(f"Content gen error: {e}")
        return {"marketing_copy": "Error generating copy", "prompts": ["food_style" for _ in range(count)]}

def queue_comfy_prompt(workflow):
    p = {"prompt": workflow}
    data = json.dumps(p).encode('utf-8')
    req = urllib.request.Request(f"http://{COMFY_SERVER}/prompt", data=data)
    return json.loads(urllib.request.urlopen(req).read())

def get_comfy_history(prompt_id):
    with urllib.request.urlopen(f"http://{COMFY_SERVER}/history/{prompt_id}") as response:
        return json.loads(response.read())

def generate_images(prompts, lora_path, output_dir):
    # Link LoRA first
    lora_filename = os.path.basename(lora_path)
    comfy_lora_path = f"/home/bl515-01/ComfyUI/models/loras/{lora_filename}"
    if not os.path.exists(comfy_lora_path):
        # Use copy instead of symlink to avoid permission/overwrite issues if repeated
        shutil.copy2(lora_path, comfy_lora_path)
        
    generated_files = []
    
    for i, prompt_text in enumerate(prompts):
        seed = random.randint(1, 1000000000)
        workflow = {
            "3": {
                "inputs": {
                    "seed": seed, "steps": 20, "cfg": 8, "sampler_name": "euler", "scheduler": "normal", "denoise": 1,
                    "model": ["10", 0], "positive": ["6", 0], "negative": ["7", 0], "latent_image": ["5", 0]
                },
                "class_type": "KSampler"
            },
            "4": {"inputs": {"ckpt_name": "v1-5-pruned-emaonly.safetensors"}, "class_type": "CheckpointLoaderSimple"},
            "5": {"inputs": {"width": 512, "height": 512, "batch_size": 1}, "class_type": "EmptyLatentImage"},
            "6": {"inputs": {"text": prompt_text, "clip": ["10", 1]}, "class_type": "CLIPTextEncode"},
            "7": {"inputs": {"text": "text, watermark, blurry", "clip": ["10", 1]}, "class_type": "CLIPTextEncode"},
            "8": {"inputs": {"samples": ["3", 0], "vae": ["4", 2]}, "class_type": "VAEDecode"},
            "9": {"inputs": {"filename_prefix": f"App_Gen_{seed}", "images": ["8", 0]}, "class_type": "SaveImage"},
            "10": {
                "inputs": {
                    "lora_name": lora_filename, "strength_model": 1.0, "strength_clip": 1.0, 
                    "model": ["4", 0], "clip": ["4", 1]
                },
                "class_type": "LoraLoader"
            }
        }
        
        try:
            print(f"Queueing prompt for seed {seed}...")
            response = queue_comfy_prompt(workflow)
            if 'prompt_id' not in response:
                print(f"Error queueing prompt: {response}")
                continue
                
            prompt_id = response['prompt_id']
            print(f"Prompt ID: {prompt_id}, waiting for generation...")
            
            start_time = time.time()
            while True:
                # Timeout after 60 seconds per image
                if time.time() - start_time > 120:
                     print(f"Timeout waiting for prompt {prompt_id}")
                     break
                     
                history = get_comfy_history(prompt_id)
                if prompt_id in history:
                    print(f"Generation complete for {prompt_id}")
                    # Find output filename
                    outputs = history[prompt_id]['outputs']['9']['images']
                    for img in outputs:
                        fname = img['filename']
                        full_path = os.path.join("/home/bl515-01/ComfyUI/output", fname)
                        print(f"Generated file: {full_path}")
                        generated_files.append(full_path)
                    break
                time.sleep(1)
        except Exception as e:
            print(f"Gen error: {e}")
            import traceback
            traceback.print_exc()
            
    if not generated_files:
        print("Warning: No images were generated successfully.")
        
    return generated_files
