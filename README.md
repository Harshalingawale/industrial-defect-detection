# 🔍 Industrial Defect Detection

> Automated visual quality inspection for manufacturing assembly lines — two complementary approaches: **deep anomaly detection (PatchCore)** and **classical computer vision (SSIM)**.

<p align="left">
  <img src="https://github.com/Harshalingawale/industrial-defect-detection/actions/workflows/ci.yml/badge.svg" alt="CI" />
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/PyTorch-DL-EE4C2C?logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/OpenCV-CV-5C3EE8?logo=opencv&logoColor=white" />
  <img src="https://img.shields.io/badge/FAISS-Similarity%20Search-009688" />
  <img src="https://img.shields.io/badge/scikit--image-SSIM-F7931E" />
  <img src="https://img.shields.io/badge/License-MIT-green" />
</p>

---

## 📌 Overview

On a production line, defective parts must be caught **before** they leave the station. This project inspects images of an engine valve-cover assembly and flags:

- ❌ Missing parts (bolts, seals, clips)
- 🔄 Wrong assembly position
- 🩹 Surface damage / scratches
- 🧲 Foreign objects
- 🌫️ Blur / out-of-focus captures

Defect detection in manufacturing is fundamentally an **anomaly-detection** problem: you have many examples of "good" parts and almost none of every possible defect. Both detectors here learn what *good* looks like and flag deviations — so they catch defect types they've never seen.

## 🧠 Two Approaches

### 1. PatchCore — Deep Anomaly Detection (`patchcore_detector.py`)
State-of-the-art unsupervised anomaly detection.

- Extracts patch-level feature embeddings from a pretrained **WideResNet-50**
- Builds a coreset memory bank of "good" features
- Scores test images by nearest-neighbour distance using **FAISS**
- Produces per-pixel anomaly heatmaps that localize the defect
- Runs on CPU (Apple-Silicon MPS fallback handled)

```bash
python patchcore_detector.py --images ./sample_data/test --good ./sample_data/good --threshold 55.0
```

### 2. SSIM — Classical Computer Vision (`ssim_detector.py`)
Lightweight, explainable, works with as few as 5–10 reference images.

1. Build a median "template" from the good reference images
2. Align each test image to the template (handles camera shift)
3. Compute the **Structural Similarity Index (SSIM)**
4. Highlight low-SSIM regions as defects
5. Apply Laplacian-variance blur detection on top

```bash
python ssim_detector.py --images ./sample_data/test --good ./sample_data/good --threshold 0.85
```

## 📊 Which One Should You Use?

| | PatchCore | SSIM |
|---|---|---|
| Accuracy on subtle defects | ⭐⭐⭐⭐ | ⭐⭐ |
| Reference images needed | 50+ | 5–10 |
| Explainability | Heatmap | Heatmap + score |
| Compute | GPU/CPU, heavier | Very light |
| Best for | Production-grade inspection | Quick PoC / low-data |

## ⚡ Quickstart

```bash
git clone https://github.com/harshalingawale/industrial-defect-detection.git
cd industrial-defect-detection
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Run the lightweight classical detector first
python ssim_detector.py --images ./sample_data/test --good ./sample_data/good
```

Results (sorted into `review/` and `blur/` folders + a CSV scorecard) are written next to the input images.

## 🗂️ Structure

```
industrial-defect-detection/
├── patchcore_detector.py   # Deep anomaly detection (WideResNet-50 + FAISS)
├── ssim_detector.py        # Classical SSIM-based detection
├── sample_data/
│   ├── good/               # Reference "known-good" images
│   └── test/               # Images to inspect
└── requirements.txt
```

## 🛠️ Tech Stack

**Python · PyTorch · torchvision · FAISS · OpenCV · scikit-image · NumPy · pandas**

## 📈 Roadmap

- [ ] Wrap detectors in a FastAPI inference service
- [ ] Benchmark against the public [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) dataset
- [ ] Export PatchCore to ONNX for edge deployment
- [ ] Streamlit demo UI with heatmap overlay

## 📝 License

MIT © [Harshal Ingawale](https://github.com/harshalingawale)

---

> *The sample images are illustrative assembly photos containing no confidential markings. To reproduce production-grade results, point the detectors at your own line images or the public MVTec AD benchmark.*
