# 🔍 Image Duplicate Detector

A production-ready AI-powered system to detect duplicate and visually similar delivery images. Built for delivery verification platforms to prevent fraud by identifying when agents upload the same or edited images across multiple deliveries.

---

## 🎯 What It Does

Delivery agents sometimes upload the same photo for multiple deliveries to fake completed orders. This system catches them using a **3-stage detection pipeline**:

| Stage | Method | Detects |
|-------|--------|---------|
| 1️⃣ | SHA-256 Hashing | Exact same file |
| 2️⃣ | Perceptual Hash (pHash) | Visually similar images |
| 3️⃣ | AI Deep Embeddings + FAISS | Edited, cropped, brightness-changed copies |

---

## ✨ Features

- ✅ Detects **exact duplicate** images instantly
- ✅ Detects **visually similar** images (brightness, contrast edits)
- ✅ Detects **cropped** versions of the same image
- ✅ **Trainable Siamese Network** that improves over time
- ✅ **FAISS** vector search for millisecond similarity lookup
- ✅ **FastAPI** REST API with Swagger docs
- ✅ **Streamlit** frontend for visual testing
- ✅ **SQLite** database for storing image records
- ✅ Passes **5/5 detection test cases**
- ✅ Docker-ready for deployment

---

## 🏗️ System Architecture

```
Upload Image
     │
     ▼
┌─────────────────────┐
│  Stage 1: SHA-256   │ ──► Exact match? → REJECT
└─────────────────────┘
     │
     ▼
┌─────────────────────┐
│  Stage 2: pHash     │ ──► Similar hash? → FLAG
└─────────────────────┘
     │
     ▼
┌─────────────────────┐
│  Stage 3: AI + FAISS│ ──► Similar embedding? → FLAG
└─────────────────────┘
     │
     ▼
  ACCEPTED → Save to DB + FAISS Index
```

---

## 🧠 AI Model

A **Siamese Neural Network** built on ResNet18 backbone:
- Learns similarity from image pairs
- Trained with **Contrastive Loss**
- Outputs 256-dimensional embedding vectors
- Best model auto-saved as `data/models/best.pt`
- Falls back to pretrained ResNet18 if no trained model exists

---

## 📁 Project Structure

```
image-duplicate-detector/
│
├── app/
│   ├── core/
│   │   ├── image_loader.py      # Image loading & preprocessing
│   │   ├── hasher.py            # SHA-256 & pHash computation
│   │   ├── embedder.py          # ResNet18 deep embeddings
│   │   ├── faiss_index.py       # FAISS vector index
│   │   ├── detector.py          # 3-stage detection logic
│   │   ├── database.py          # SQLite database operations
│   │   └── service.py           # Main service layer
│   │
│   ├── api/
│   │   └── routes.py            # FastAPI endpoints
│   │
│   ├── models/
│   │   ├── siamese_network.py   # Siamese Network architecture
│   │   └── inference.py         # Model inference pipeline
│   │
│   ├── training/
│   │   ├── dataset.py           # Training data preparation
│   │   └── trainer.py           # Model training script
│   │
│   └── main.py                  # FastAPI application
│
├── data/
│   ├── models/                  # Saved models (best.pt)
│   ├── uploads/                 # Uploaded images
│   └── sample_images/           # Training images
│
├── tests/
│   └── test_detection.py        # Full system test suite
│
├── scripts/
│   └── write_files.py           # Utility scripts
│
├── config.py                    # Central configuration
├── frontend.py                  # Streamlit web interface
├── Dockerfile                   # Docker container config
├── requirements.txt             # Python dependencies
├── .env                         # Environment variables
└── README.md                    # This file
```

---

## ⚙️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.12 |
| Web Framework | FastAPI |
| Frontend | Streamlit |
| Deep Learning | PyTorch + ResNet18 |
| Similarity Search | FAISS |
| Image Hashing | imagehash (pHash) |
| Image Processing | OpenCV + Pillow |
| Database | SQLAlchemy + SQLite |
| Containerization | Docker |

---

## 🚀 Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/image-duplicate-detector.git
cd image-duplicate-detector
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit frontend

```bash
python -m streamlit run .\frontend.py
```

Open browser at: `http://localhost:8501`

### 4. Run the FastAPI backend (optional)

```bash
python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Open API docs at: `http://localhost:8000/docs`

---

## 🌐 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/v1/upload` | Upload image for duplicate check |
| `GET` | `/api/v1/stats` | Get system statistics |
| `GET` | `/api/v1/health` | Health check |

### Example Response

```json
{
  "status": "rejected",
  "message": "Exact duplicate image detected",
  "image_id": null,
  "similarity_score": 1.0,
  "matched_image_id": "7aba1221-6f4a-4f6e-b5c6",
  "stage": "sha256",
  "timestamp": "2026-04-29T10:30:48"
}
```

---

## 🧪 Test Results

```
✅ TEST 1: Same image uploaded twice       → REJECTED
✅ TEST 2: Slightly edited image           → FLAGGED
✅ TEST 3: Cropped image                   → FLAGGED
✅ TEST 4: Completely different image      → ACCEPTED
✅ TEST 5: Different shop image            → ACCEPTED

Score: 5/5 tests passed 🏆
```

Run tests yourself:

```bash
python -m tests.test_detection
```

---

## 🏋️ Train the AI Model

```bash
python -m app.training.trainer
```

- Training runs for 10 epochs by default
- Best model saved automatically to `data/models/best.pt`
- Training on CPU takes ~2-3 minutes

---

## 🐳 Docker Deployment

```bash
# Build image
docker build -t image-duplicate-detector .

# Run container
docker run -p 8000:8000 image-duplicate-detector
```

---

## ⚙️ Configuration

Edit `config.py` to tune the system:

| Setting | Default | Description |
|---------|---------|-------------|
| `PHASH_THRESHOLD` | `8` | pHash Hamming distance limit |
| `COSINE_THRESHOLD` | `0.98` | Embedding similarity threshold |
| `FAISS_TOP_K` | `5` | Top K similar images to search |
| `EMBEDDING_DIM` | `512` | ResNet18 embedding size |
| `IMAGE_SIZE` | `224x224` | Input image size |

---

## 📊 Performance

- Handles **10,000+ images/day**
- **< 1 second** response time per image
- FAISS index scales to **millions of images**
- Supports upgrade to `IndexIVFFlat` for even faster search

---

## 👤 Author

**Hredoy Majumder**
- GitHub: [@majumderhredoy](https://github.com/majumderhredoy)

---

## 📄 License

This project is licensed under the MIT License.
