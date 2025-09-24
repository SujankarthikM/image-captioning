# 🖼️ Image Captioning Model

This repository contains a **full-stack image captioning project** that uses a deep learning model to generate descriptive captions for images.  
The project is built with a **backend powered by PyTorch + Flask** and a **frontend created with Next.js**, providing a clean and user-friendly web interface.

At the core of the system is a **modern neural network** that employs a **ResNet101 encoder** to extract features from images and a **Transformer decoder** to generate captions.

---

## ✨ Key Features and Improvements

- **Transformer Decoder** – Replaces traditional LSTMs with a Transformer-based decoder for improved performance.  
- **Multi-Head Attention** – Better captures relationships between image regions and words.  
- **Robust Training Process**:
  - Learning rate scheduling
  - Validation with early stopping
  - Data augmentation
  - Label smoothing
  - Mixed-precision training for efficiency
- **Explainable AI (XAI)** – The `xai.ipynb` notebook uses **SHAP (SHapley Additive exPlanations)** to explain how different image regions contribute to words in the caption.

---

## 🏗️ Architecture

The system follows a standard **encoder-decoder** structure:

- **Encoder**:  
  - Pre-trained **ResNet101** extracts feature vectors from images.  
  - Output features (2048-dim) are projected into a smaller embedding space with a linear layer.  
- **Decoder**:  
  - Transformer-based decoder with multi-head attention.  
  - Takes image features + previously generated words to predict the next word.  
  - Uses positional encoding to maintain sequence order.  
- **Tokenizer**:  
  - Uses Hugging Face's `bert-base-uncased` tokenizer for text handling.

---

## ⚙️ Setup and Installation

### 🔹 Backend (Python + Flask)

1. **Clone the repository**:
   ```bash
   git clone https://github.com/sujankarthikm/image-captioning.git
   cd image-captioning
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Start the Flask server**:
   ```bash
   python main.py
   ```

### 🔹 Frontend (Next.js)

1. **Navigate to frontend directory**:
   ```bash
   cd image-captioner-frontend
   ```

2. **Install dependencies**:
   ```bash
   npm install
   # or
   pnpm install
   ```

3. **Start development server**:
   ```bash
   npm run dev
   ```

---

## 🚀 Usage

1. Start both the backend (Flask) and frontend (Next.js).
2. Open the frontend in your browser.
3. Upload an image (drag & drop supported).
4. The frontend sends the image to the Flask API.
5. The API uses the trained model to generate a caption.
6. The caption is displayed on the webpage.

---

## 📂 Repository Structure

```
image-captioning/
├── archive/                # Dataset (Images + captions.txt)
├── firstcode.ipynb         # Training notebook
├── xai.ipynb               # SHAP explainability notebook
├── main.py                 # Flask backend server
├── main1.py                # Alternative Flask server
├── requirements.txt        # Python dependencies
└── image-captioner-frontend/
    ├── package.json        # Frontend dependencies
    ├── pages/              # Next.js pages
    └── components/         # UI components
```

---

## 🧠 Explainability (XAI)

The `xai.ipynb` notebook uses SHAP to visualize feature importance.  
Highlights which image regions influenced specific words in the caption.

---
