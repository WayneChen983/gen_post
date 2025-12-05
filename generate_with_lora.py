import json
import urllib.request
import urllib.parse
import time
import random

SERVER_ADDRESS = "127.0.0.1:8188"
PROMPTS_FILE = "/home/bl515-01/post_pic/generated_prompts.json"
LORA_NAME = "food_style_lora.safetensors"
CHECKPOINT_NAME = "v1-5-pruned-emaonly.safetensors"

def queue_prompt(prompt):
    p = {"prompt": prompt}
    data = json.dumps(p).encode('utf-8')
    req = urllib.request.Request(f"http://{SERVER_ADDRESS}/prompt", data=data)
    try:
        return json.loads(urllib.request.urlopen(req).read())
    except urllib.error.HTTPError as e:
        print(f"HTTP Error: {e.code}")
        print(e.read().decode('utf-8'))
        raise

def get_history(prompt_id):
    with urllib.request.urlopen(f"http://{SERVER_ADDRESS}/history/{prompt_id}") as response:
        return json.loads(response.read())

def create_workflow(positive_prompt, seed):
    # Workflow with LoRA
    workflow = {
        "3": {
            "inputs": {
                "seed": seed,
                "steps": 20,
                "cfg": 8,
                "sampler_name": "euler",
                "scheduler": "normal",
                "denoise": 1,
                "model": ["10", 0], # Connect to LoRA
                "positive": ["6", 0],
                "negative": ["7", 0],
                "latent_image": ["5", 0]
            },
            "class_type": "KSampler"
        },
        "4": {
            "inputs": {
                "ckpt_name": CHECKPOINT_NAME
            },
            "class_type": "CheckpointLoaderSimple"
        },
        "5": {
            "inputs": {
                "width": 512,
                "height": 512,
                "batch_size": 1
            },
            "class_type": "EmptyLatentImage"
        },
        "6": {
            "inputs": {
                "text": positive_prompt,
                "clip": ["10", 1] # Connect to LoRA
            },
            "class_type": "CLIPTextEncode"
        },
        "7": {
            "inputs": {
                "text": "text, watermark, blurry, low quality",
                "clip": ["10", 1] # Connect to LoRA
            },
            "class_type": "CLIPTextEncode"
        },
        "8": {
            "inputs": {
                "samples": ["3", 0],
                "vae": ["4", 2]
            },
            "class_type": "VAEDecode"
        },
        "9": {
            "inputs": {
                "filename_prefix": "FoodStyle_LoRA",
                "images": ["8", 0]
            },
            "class_type": "SaveImage"
        },
        "10": {
            "inputs": {
                "lora_name": LORA_NAME,
                "strength_model": 1.0,
                "strength_clip": 1.0,
                "model": ["4", 0],
                "clip": ["4", 1]
            },
            "class_type": "LoraLoader"
        }
    }
    return workflow

def main():
    # Load prompts
    with open(PROMPTS_FILE, 'r') as f:
        data = json.load(f)
    
    prompts = data['prompts']
    print(f"Loaded {len(prompts)} prompts.")
    
    for i, prompt_text in enumerate(prompts):
        print(f"\nProcessing Prompt {i+1}: {prompt_text}")
        seed = random.randint(1, 1000000000)
        workflow = create_workflow(prompt_text, seed)
        
        try:
            response = queue_prompt(workflow)
            prompt_id = response['prompt_id']
            print(f"Prompt ID: {prompt_id}")
            
            print("Waiting for generation...")
            while True:
                history = get_history(prompt_id)
                if prompt_id in history:
                    print("Generation complete!")
                    break
                time.sleep(1)
        except Exception as e:
            print(f"Failed to generate image: {e}")

if __name__ == "__main__":
    main()
