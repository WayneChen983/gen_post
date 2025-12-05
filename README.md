# 🍽️ AI Food Photography Studio (gen_post)

這是一個全自動化的 AI 圖像生成與行銷文案創作平台。專為美食攝影設計，能夠學習特定攝影風格，並生成高品質的行銷素材。

![Demo](https://via.placeholder.com/800x400?text=AI+Food+Photography+Studio+Demo)

## 🚀 Pipeline (工作流程)

系統採用端到端 (End-to-End) 的自動化流程，使用者只需上傳一個 ZIP 檔即可完成所有工作。

```mermaid
graph TD
    A[User Upload ZIP] -->|Images + Optional descriptions.json| B(Preprocessing)
    B --> C{Has descriptions.json?}
    C -->|Yes| D[Load Captions]
    C -->|No| E[Gemini Auto-Captioning]
    D --> F[Prepare Dataset]
    E --> F
    F --> G[LoRA Training (Kohya_ss)]
    G -->|Output .safetensors| H[Model Ready]
    
    I[User Input Settings] -->|Theme, Count| J[Gemini Content Gen]
    J -->|Prompts + Copy| K[ComfyUI Generation]
    H --> K
    K --> L[Final Output: Images + Text]
```

### 詳細步驟：

1.  **資料上傳 (Data Ingestion)**
    *   使用者上傳包含 20-30 張圖片的 ZIP 檔案。
    *   (選填) ZIP 內可包含 `descriptions.json` 以指定每張圖片的描述。

2.  **預處理 (Preprocessing)**
    *   **解壓縮**：系統自動解壓縮並處理子目錄圖片。
    *   **自動標註**：若無提供描述檔，系統呼叫 **Google Gemini API** 為每張圖片生成詳細的風格描述 (Caption)。
    *   **資料集格式化**：自動整理成 Kohya_ss 訓練所需的目錄結構。

3.  **模型訓練 (Model Training)**
    *   使用 `sd-scripts` (Kohya_ss) 進行 **LoRA (Low-Rank Adaptation)** 訓練。
    *   基底模型：Stable Diffusion v1.5。
    *   訓練目標：學習圖片中的光影、構圖與美食質感 (Token: `food_style`)。

4.  **內容生成 (Content Generation)**
    *   **文案創作**：根據使用者設定的主題 (Theme)，使用 Gemini 生成吸睛的社群行銷文案 (繁體中文)。
    *   **提示詞設計**：Gemini 自動生成包含 `food_style` 觸發詞的 Stable Diffusion Prompts。

5.  **影像合成 (Image Synthesis)**
    *   透過 API 呼叫本地的 **ComfyUI** 服務。
    *   動態載入剛訓練好的 LoRA 模型。
    *   生成高解析度美食圖片。

## 🛠️ 安裝與執行

###系統需求
*   OS: Linux (推薦 Ubuntu) / Windows WSL2
*   GPU: NVIDIA GPU (建議 VRAM 8GB+)
*   Python: 3.10+

### 安裝步驟

1.  **Clone 專案**
    ```bash
    git clone https://github.com/WayneChen983/gen_post.git
    cd gen_post
    ```

2.  **安裝依賴**
    ```bash
    pip install streamlit requests
    # 需自行安裝 ComfyUI 與 sd-scripts 依賴
    ```

3.  **設定 API Key**
    編輯 `post_pic/backend.py`，填入您的 Google Gemini API Key：
    ```python
    API_KEY = "YOUR_GEMINI_API_KEY"
    ```

### 啟動服務

1.  **啟動 ComfyUI** (後端影像生成服務)
    ```bash
    cd ComfyUI
    python main.py --listen 127.0.0.1 --port 8188
    ```

2.  **啟動 Web App** (前端介面)
    ```bash
    cd post_pic
    streamlit run app.py
    ```
    瀏覽器打開 `http://localhost:8501` 即可使用。

## 📂 專案結構

*   `post_pic/`
    *   `app.py`: Streamlit 前端介面程式。
    *   `backend.py`: 主要邏輯 (處理資料、訓練呼叫、ComfyUI 串接)。
    *   `descriptions.json`: 範例描述檔。
*   `lora_training/`: 訓練過程中產生的臨時檔案與模型。

## 📝 版本紀錄

*   **v1.0**: 初始發布。支援自動訓練與生成，整合 Gemini 與 ComfyUI。
*   **v1.1**: 更新訓練流程，支援讀取 `descriptions.json`，優化錯誤處理。

---
Powered by **Google Gemini** & **Stable Diffusion**
