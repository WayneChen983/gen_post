import streamlit as st
import os
import shutil
import backend
import time

st.set_page_config(page_title="AI Food Studio", layout="wide")

st.title("🍽️ AI Food Photography Studio")
st.markdown("Upload your food photos, and we'll create a custom AI model to generate stunning new visuals and marketing copy.")

# Session state for persistence
if 'working_dir' not in st.session_state:
    st.session_state.working_dir = f"/home/bl515-01/app_workspace_{int(time.time())}"
    os.makedirs(st.session_state.working_dir, exist_ok=True)

# Sidebar
with st.sidebar:
    st.header("Configuration")
    st.info("System Ready")
    if st.button("Reset Workspace"):
        if os.path.exists(st.session_state.working_dir):
            shutil.rmtree(st.session_state.working_dir)
        st.session_state.working_dir = f"/home/bl515-01/app_workspace_{int(time.time())}"
        os.makedirs(st.session_state.working_dir, exist_ok=True)
        st.experimental_rerun()

# Main Interface
col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("1. Upload Training Data")
    uploaded_file = st.file_uploader("Upload a ZIP file containing 20-30 food images", type="zip")
    
    st.subheader("2. Generation Settings")
    theme = st.text_input("Theme / Concept", placeholder="e.g., Luxury Afternoon Tea in Paris")
    img_count = st.slider("Number of Images", 1, 4, 2)
    copy_length = st.selectbox("Marketing Copy Length", ["Short (Social Media)", "Medium (Blog)", "Long (Article)"])
    
    start_btn = st.button("🚀 Start Magic Generation", type="primary", disabled=not uploaded_file)

with col2:
    st.subheader("3. Results")
    
    if start_btn and uploaded_file:
        status_container = st.empty()
        progress_bar = st.progress(0)
        
        try:
            # Step 1: Unzip
            status_container.info("📂 Unzipping and analyzing images...")
            zip_path = os.path.join(st.session_state.working_dir, "upload.zip")
            with open(zip_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            extract_dir = os.path.join(st.session_state.working_dir, "raw_images")
            backend.unzip_file(zip_path, extract_dir)
            progress_bar.progress(10)
            
            # Step 2: Prepare Dataset
            status_container.info("🏷️ Analyzing image styles and captioning...")
            training_root, img_dir, model_dir = backend.prepare_dataset(extract_dir, st.session_state.working_dir)
            progress_bar.progress(30)
            
            # Step 3: Train
            status_container.info("🧠 Training custom AI model... (This usually takes 5-8 minutes)")
            lora_path = backend.train_lora(training_root, output_name="app_lora")
            progress_bar.progress(70)
            
            # Step 4: Generate Content
            status_container.info("✍️ Writing marketing copy and designing prompts...")
            content = backend.generate_marketing_content(theme, img_count, copy_length)
            
            st.markdown("### 📝 Marketing Copy")
            st.success(content['marketing_copy'])
            
            with st.expander("View Generated Prompts"):
                st.json(content['prompts'])
            
            progress_bar.progress(80)
            
            # Step 5: Generate Images
            status_container.info("🎨 Synthesizing final images...")
            generated_images = backend.generate_images(content['prompts'], lora_path, st.session_state.working_dir)
            progress_bar.progress(100)
            status_container.success("✨ Generation Complete!")
            
            # Display Images
            st.markdown("### 🖼️ Generated Visuals")
            
            if not generated_images:
                st.error("⚠️ No images were generated. This suggests an issue with the generation process.")
            else:
                img_cols = st.columns(len(generated_images))
                for idx, img_path in enumerate(generated_images):
                    with img_cols[idx]:
                        st.image(img_path, caption=f"Image {idx+1}", use_column_width=True)
                    
        except Exception as e:
            status_container.error(f"An error occurred: {str(e)}")
            st.exception(e)

    elif not uploaded_file:
        st.info("👈 Please upload a ZIP file to begin.")
