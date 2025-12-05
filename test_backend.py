import backend
import os
import shutil

# Setup dummy data
work_dir = "/home/bl515-01/test_backend_work"
os.makedirs(work_dir, exist_ok=True)
img_dir = os.path.join(work_dir, "img")
os.makedirs(img_dir, exist_ok=True)

# Copy some images from previous test
src_dir = "/home/bl515-01/post_pic/test_pic"
# Just take 5 images
for f in os.listdir(src_dir)[:5]:
    if f.lower().endswith(('.png', '.jpg', '.jpeg')):
        shutil.copy(os.path.join(src_dir, f), os.path.join(img_dir, f))

print("Preparing dataset...")
training_root, _, _ = backend.prepare_dataset(img_dir, work_dir)

print("Testing training function...")
try:
    lora_path = backend.train_lora(training_root, output_name="test_lora")
    print(f"Success! LoRA saved at {lora_path}")
except Exception as e:
    print(f"Failed: {e}")
