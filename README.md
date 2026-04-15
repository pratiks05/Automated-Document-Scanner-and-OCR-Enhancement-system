# 📄 DocScan AI — Automated Document Scanner & OCR System

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://your-app.streamlit.app)
![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

A complete end-to-end **Automated Document Scanner** built with Python, OpenCV, and Streamlit.  
Upload a photo of any document → get a flat, enhanced scan + extracted text via OCR.

---

## 🚀 Live Demo

👉 **[Try it on Streamlit Cloud](https://your-app.streamlit.app)**

---

## 🖼️ Screenshots

| Step | Description |
|------|-------------|
| Edge Detection | Canny algorithm detects document boundaries |
| Contour Detection | Largest quadrilateral identified as document |
| Perspective Warp | Bird's-eye flat view of the document |
| Scan Enhancement | Adaptive threshold for B&W scan effect |
| OCR Extraction | Tesseract reads text from the scan |

---

## ⚙️ Features

- 📤 Upload any image (JPG, PNG, BMP, TIFF, WebP)
- 🔍 Automatic document edge & boundary detection
- 📐 Perspective correction (flatten angled photos)
- 🖨️ Scan enhancement (adaptive thresholding)
- 📝 OCR text extraction via Tesseract
- ⬇️ Download the scanned image or extracted text
- 🎛️ Sidebar controls for fine-tuning parameters
- 📊 Step-by-step pipeline visualization

---

## 🛠️ Tech Stack

| Library | Purpose |
|---------|---------|
| `streamlit` | Web UI framework |
| `opencv-python-headless` | Image processing & computer vision |
| `numpy` | Numerical operations |
| `Pillow` | Image I/O |
| `pytesseract` | OCR text extraction |

---

## 📁 Project Structure

```
CV project/
│
├── app.py                  # Main Streamlit application
├── utils.py                # Image processing functions
├── requirements.txt        # Python dependencies
├── generate_sample.py      # Generate sample test image
├── gen_certificate.py      # Generate certificate test image
├── sample_document.jpg     # Sample test document
│
└── .streamlit/
    └── config.toml         # Streamlit configuration
```

---

## 🔧 Core Functions (`utils.py`)

| Function | Description |
|----------|-------------|
| `preprocess_image()` | Convert to grayscale + Gaussian blur |
| `detect_edges()` | Canny edge detection with dilation |
| `find_document_contour()` | Find largest 4-point quadrilateral |
| `apply_perspective_transform()` | Warp document to flat top-down view |
| `enhance_scan()` | Adaptive threshold → B&W scan look |
| `extract_text()` | Tesseract OCR on the enhanced scan |

---

## 🏃 Run Locally

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
cd YOUR_REPO_NAME
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Install Tesseract OCR *(for text extraction)*
- **Windows:** Download from [UB-Mannheim](https://github.com/UB-Mannheim/tesseract/wiki)
- **Linux:** `sudo apt install tesseract-ocr`
- **Mac:** `brew install tesseract`

### 4. Run the app
```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## ☁️ Deploy on Streamlit Cloud

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click **New app** → select your repo
4. Set **Main file path** to `app.py`
5. Click **Deploy**

> Tesseract is pre-installed on Streamlit Cloud — OCR works out of the box!

---

## 📖 How It Works

```
Upload Image
     │
     ▼
Grayscale + Gaussian Blur  (reduce noise)
     │
     ▼
Canny Edge Detection  (find boundaries)
     │
     ▼
Find Largest Quadrilateral Contour  (document outline)
     │
     ▼
Perspective Transform  (flatten to top-down view)
     │
     ▼
Adaptive Thresholding  (simulate scanner B&W)
     │
     ▼
Tesseract OCR  (extract text)
```

---

## 📄 License

MIT License — free to use, modify, and distribute.

---

## 👨‍💻 Author

Built as a Computer Vision project using Python + OpenCV + Streamlit.
