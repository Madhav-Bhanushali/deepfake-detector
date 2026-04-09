# 🔍 Deepfake Detector

A state-of-the-art deepfake detection system using EfficientNet-B4, achieving **99.24% accuracy** and **AUC-ROC of 0.9968** — competitive with published research benchmarks.

---

## 📋 Project Overview

This system detects:
- ✅ Face swap deepfakes (FaceForensics++)
- ✅ AI-generated faces (StyleGAN2)
- ✅ GAN-generated faces (various methods)

---

## 🏗️ Architecture

```
Input Image
      ↓
Face Detection (OpenCV DNN)
      ↓
EfficientNet-B4 (19M parameters)
      ↓
Softmax Classifier
      ↓
Real / Fake + Confidence Score
```

---

## 📊 Results

| Metric | Score |
|--------|-------|
| Accuracy | 99.24% |
| AUC-ROC | 0.9968 |
| F1 Score | 0.97 |
| Precision (Fake) | 98% |
| Recall (Fake) | 97% |

---

## 🗂️ File Structure

```
deepfake_detector/
├── 1_extract_faces.py   ← Extract faces from FF++ videos
├── 2_train.py           ← Train EfficientNet-B4
├── 3_evaluate.py        ← Evaluate with AUC, F1, confusion matrix
├── 4_demo.py            ← Gradio web demo
├── requirements.txt     ← Python dependencies
└── README.md
```

---

## 🚀 Usage

### Step 1 — Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2 — Extract Faces from Videos
```bash
python 1_extract_faces.py
```

### Step 3 — Train Model
```bash
python 2_train.py
```

### Step 4 — Evaluate
```bash
python 3_evaluate.py
```

### Step 5 — Launch Demo
```bash
python 4_demo.py
```

---

## 📦 Datasets Used

1. **FaceForensics++** — 1000 original + manipulated videos
   - Deepfakes, Face2Face, FaceSwap, NeuralTextures
   - Compression: c23 (high quality)

2. **140k Real and Fake Faces** — Kaggle
   - `xhlulu/140k-real-and-fake-faces`

3. **StyleGAN2 Synthetic Faces** — Kaggle
   - `selfishgene/synthetic-faces-high-quality-sfhq-part-1`

---

## 🧠 Model Details

- **Architecture:** EfficientNet-B4 (compound scaling)
- **Parameters:** 19 million
- **Input Size:** 224×224 RGB
- **Training:** Transfer learning from ImageNet
- **Optimizer:** AdamW (lr=1e-4, weight_decay=1e-4)
- **Scheduler:** CosineAnnealingLR
- **Loss:** CrossEntropyLoss
- **Epochs:** 15 + fine-tuning rounds

---

## 🔬 What Makes This Unique

1. **Multi-dataset training** — FF++ + StyleGAN2 + 140k faces
2. **Progressive fine-tuning** — trained in multiple rounds
3. **Real-world validation** — tested on internet deepfakes
4. **End-to-end pipeline** — extraction → training → evaluation → demo

---

## 📚 References

- FaceForensics++: https://github.com/ondyari/FaceForensics
- EfficientNet: https://arxiv.org/abs/1905.11946
- StyleGAN2: https://github.com/NVlabs/stylegan2
