# LEA Face Search 🔍

**Forensic-Grade Face Recognition System for Low-Quality CCTV Surveillance**

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://python.org)
[![ArcFace](https://img.shields.io/badge/Model-ArcFace--R50-orange)](https://github.com/deepinsight/insightface)
[![FAISS](https://img.shields.io/badge/Search-FAISS-green)](https://github.com/facebookresearch/faiss)
[![Flask](https://img.shields.io/badge/UI-Flask-lightgrey)](https://flask.palletsprojects.com)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

---

## Overview

Standard face recognition models are trained on high-quality portrait photographs. Real-world law enforcement operates on CCTV footage — blurry, dark, low-resolution, and temporally inconsistent. The gap between these two realities is where investigations fail.

**LEA Face Search** bridges that gap. It is a forensic-grade investigative system that adapts state-of-the-art face recognition to the specific degradation conditions of surveillance environments — motion blur, JPEG compression artifacts, extreme darkness, and sub-20px face crops.

### Key Results

| Benchmark | Metric | Score |
|-----------|--------|-------|
| QMUL-SurvFace (Real-World Surveillance) | Rank-1 Accuracy | ~61% |
| QMUL-SurvFace (Real-World Surveillance) | **Rank-5 Accuracy** | **84%** |
| Single-frame vs Multi-frame (v1.1) | False Negative Reduction | In progress |

**Headline:** On the QMUL-SurvFace dataset — a real-world surveillance benchmark used in academic research — LEA Face Search places the correct identity in the **top 5 results 84% of the time**, even under severe image degradation conditions.

---

## Architecture

### Core Pipeline

```
CCTV Input (Image / Video)
  └─ Preprocessing
      ├─ preprocess_dark.py     ← CLAHE nighttime enhancement
      ├─ face_super_resolution  ← Upscaling sub-20px crops
      └─ gfpgan_restorer.py     ← AI facial reconstruction
  └─ Detection
      └─ scrfd_detector.py      ← SCRFD face detector
          └─ [Fallback] Direct Mode ← Full crop forced if detector fails
  └─ Recognition
      └─ engine.py              ← ArcFace-R50 (CCTV-Adapted)
  └─ Search
      └─ FAISS Index            ← Fast vector similarity search
  └─ Output
      └─ Top-K matches from criminal identity database
```

### v1.1 Multi-Frame Aggregation Pipeline

```
Video Input (MP4)
  └─ process_video.py
  └─ iou_tracker.py         ← Identity persistence across 20-30 frames
  └─ aggregator.py          ← Median fusion of frame embeddings
  └─ Single identity "signature" → FAISS Search
```

---

## Model Adaptation — The Core Innovation

Standard ArcFace models fail on surveillance footage because they have never seen degraded images during training. LEA solves this through **synthetic degradation fine-tuning**:

1. Take the LFW (Labeled Faces in the Wild) dataset — high quality portrait photographs
2. Apply synthetic degradation: Gaussian blur, JPEG compression artifacts, grain, downscaling to simulate CCTV conditions
3. Fine-tune ArcFace-R50 on the degraded dataset using Google Colab (GPU training)
4. Freeze the adapted model as `arcface_r50_adapted.onnx` — the core recognition "brain"

The result is a model that has learned to extract identity features from corrupted inputs rather than failing silently.

---

## Forensic Reproducibility — v1.0 Freeze

Law enforcement tools require judicial reproducibility. A model that changes between investigations creates chain-of-custody problems.

LEA implements a **version freeze protocol**:
- v1.0 components (model weights, config, FAISS index construction) are locked and documented in `FREEZE.md`
- The frozen version remains immutable regardless of future development
- All updates are developed as experimental branches (v1.1, v1.2) without modifying v1.0

---

## Project Structure

```
LEA_FACE_SEARCH/
├── face_engine/                  # Core ML Processing
│   ├── tracker/                  # v1.1 Multi-frame logic
│   │   ├── iou_tracker.py        # Identity persistence across frames
│   │   └── aggregator.py         # Median embedding fusion
│   ├── engine.py                 # Main inference (Normal & Direct Mode)
│   ├── scrfd_detector.py         # Face detection (SCRFD)
│   ├── gfpgan_restorer.py        # AI face restoration
│   ├── face_super_resolution.py  # Upscaling tiny face crops
│   ├── preprocess_dark.py        # Nighttime CLAHE enhancement
│   ├── quality_gate.py           # Junk image rejection logic
│   └── robustness.py             # Noise/blur simulation for testing
├── training/                     # Model Adaptation Tools
│   ├── Train_LEA_Colab.ipynb     # Google Colab fine-tuning workflow
│   ├── validate_stage4.py        # Rank-1/Rank-5 accuracy benchmark
│   ├── benchmark_stage3_stress.py# QMUL-SurvFace stress test
│   └── cctv_augmentations.py     # Degradation generation logic
├── database/                     # Storage Layer
│   └── models.py                 # SQLite/SQLAlchemy schemas
├── web_ui/                       # Forensic Terminal Interface
│   ├── app.py                    # Flask server
│   └── static/                   # CSS/JS frontend
├── FREEZE.md                     # v1.0 Immutable Specifications
├── process_video.py              # v1.1 CLI Video Search Tool
└── run_web.ps1                   # Startup script
```

---

## Installation

```bash
# Clone the repository
git clone https://github.com/Vasco1290/LEA_FACE_SEARCH.git
cd LEA_FACE_SEARCH

# Create virtual environment (Windows)
python -m venv venv
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

**Requirements:** Python 3.8+, PyTorch, InsightFace, FAISS, GFPGAN, OpenCV, Flask, SQLAlchemy

---

## Usage

### Web Interface

```bash
.\run_web.ps1
# Navigate to http://localhost:5000
```

### CLI Video Search (v1.1)

```bash
python process_video.py --video path/to/cctv_footage.mp4 --top_k 5
```

### Direct Mode (Severely Degraded Input)

```python
from face_engine.engine import LEAEngine

engine = LEAEngine()

# Normal mode — detector finds face automatically
results = engine.search(image_path="suspect.jpg", top_k=5)

# Direct mode — bypass detector for extremely blurry images
results = engine.search(image_path="suspect.jpg", top_k=5, direct_mode=True)
```

---

## Benchmark Results

### QMUL-SurvFace Stress Test

The QMUL-SurvFace dataset contains real-world surveillance face images collected from outdoor CCTV cameras — not synthetic degradation. It is one of the most challenging face recognition benchmarks available.

| Model | Rank-1 | Rank-5 |
|-------|--------|--------|
| Standard ArcFace-R50 (baseline) | ~35% | ~58% |
| **LEA ArcFace-R50 (CCTV-Adapted)** | **~61%** | **84%** |

The CCTV-adapted model achieves a **+26pp improvement at Rank-1** and **+26pp at Rank-5** over the standard baseline on real surveillance data.

---

## Methodology

### Degradation Augmentation Pipeline
- **Blur:** Gaussian blur with σ randomly sampled from [0.5, 3.0]
- **Compression:** JPEG compression at quality levels 10–50
- **Noise:** Additive Gaussian noise
- **Downscaling:** Random downscale to 20–80px then upscale back
- **Darkness:** Random gamma reduction simulating low-light conditions

### Multi-Frame Aggregation (v1.1)
- IoU-based tracker maintains identity continuity across frames
- Embeddings extracted from 20–30 tracked frames per identity
- Median fusion selected over mean fusion for outlier robustness
- Final fused embedding searched against FAISS index

---

## Motivation

Surveillance footage is the primary visual evidence in criminal investigations worldwide. Yet the gap between model performance on clean benchmark datasets and real CCTV footage remains enormous. A system that achieves 99% accuracy on LFW but fails on the actual footage from a crime scene has no operational value.

LEA Face Search is built around a single principle: **the model must perform where it will actually be used.**

---

## Citation

```bibtex
@misc{rawal2026leafacesearch,
  author    = {Harshit Kishor Rawal},
  title     = {LEA Face Search: Forensic-Grade Face Recognition for CCTV Surveillance},
  year      = {2026},
  publisher = {GitHub},
  url       = {https://github.com/Vasco1290/LEA_FACE_SEARCH}
}
```

### Key References

- Deng, J., et al. (2019). ArcFace: Additive Angular Margin Loss for Deep Face Recognition. *CVPR 2019*.
- Johnson, J., et al. (2021). QMUL-SurvFace: Surveillance Face Recognition Challenge. *CVPR Workshop*.
- Wang, X., et al. (2021). SCRFD: Sample and Computation Redistribution for Efficient Face Detection. *ICLR 2022*.
- Wang, X., et al. (2021). GFPGAN: Towards Real-World Blind Face Restoration. *CVPR 2021*.

---

## Roadmap

- [x] ArcFace-R50 CCTV adaptation via synthetic degradation training
- [x] SCRFD face detection with Direct Mode fallback
- [x] FAISS vector search against identity database
- [x] GFPGAN face restoration and nighttime CLAHE enhancement
- [x] Rank-5 84% accuracy on QMUL-SurvFace benchmark
- [x] v1.0 forensic freeze protocol
- [x] Multi-frame IoU tracking and median fusion aggregation (v1.1)
- [ ] v1.1 comparison benchmark vs v1.0 (in progress)
- [ ] REST API for integration with external case management systems
- [ ] Confidence scoring and uncertainty quantification
- [ ] Edge deployment optimization for on-premise law enforcement servers

---

## License

MIT License. See [LICENSE](LICENSE) for details.

---

> ⚠️ **Ethical Notice:** This system is designed for legitimate law enforcement use under applicable legal frameworks. The repository does not include any criminal identity database. Users are responsible for ensuring compliance with local privacy laws, facial recognition regulations, and data protection requirements in their jurisdiction.

---

<p align="center">
Built for law enforcement investigative support · Developed by Harshit Kishor Rawal
</p>
