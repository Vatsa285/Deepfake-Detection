# 🛡️ Deepfake Detection Using EfficientNet-B2

A deep learning-based deepfake detection system that leverages **EfficientNet-B2 (NoisyStudent)** for binary classification of real vs. manipulated facial images and videos. The project includes a complete end-to-end pipeline — from raw video preprocessing and face extraction to model training, evaluation, and inference on both images and videos.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Pipeline Stages](#pipeline-stages)
  - [Stage 1 — Data Acquisition](#stage-1--data-acquisition)
  - [Stage 2 — Frame Extraction](#stage-2--frame-extraction)
  - [Stage 3 — Face Extraction](#stage-3--face-extraction)
  - [Stage 4 — Model Training](#stage-4--model-training)
  - [Stage 5 — Evaluation](#stage-5--evaluation)
  - [Stage 6 — Inference](#stage-6--inference)
- [Results](#results)
- [Installation](#installation)
- [Usage](#usage)
- [Configuration](#configuration)
- [Technologies Used](#technologies-used)
- [References](#references)
- [License](#license)

---

## Overview

Deepfakes are AI-generated synthetic media where a person's likeness is replaced with someone else's. They pose significant threats to information integrity, privacy, and security. This project implements a robust deepfake detection classifier capable of analyzing both **individual images** and **full videos** frame-by-frame.

### Key Highlights

- **Model**: EfficientNet-B2 with NoisyStudent pre-training (`tf_efficientnet_b2_ns`) via the `timm` library, with an automatic fallback to ResNet-50 if `timm` is unavailable.
- **Face Detection**: YOLOv10L-Face for precise face localization during preprocessing and video inference.
- **AUC Score**: **0.9503** on the FaceForensics++ (C23) test set.
- **Optimal Threshold**: **0.7380** determined via Youden's J statistic for balanced sensitivity and specificity.
- **Mixed Precision Training**: Utilizes CUDA AMP for faster training with reduced memory footprint.
- **Video-Level Detection**: Frame-by-frame analysis with aggregated probability scoring and visualization.

---

## Architecture

```
┌──────────────────────────────────────────────────────────┐
│                    INPUT (Image / Video)                  │
└────────────────────────┬─────────────────────────────────┘
                         │
                         ▼
┌──────────────────────────────────────────────────────────┐
│              YOLOv10L-Face — Face Detection               │
│         (Localize and crop facial regions)                │
└────────────────────────┬─────────────────────────────────┘
                         │
                         ▼
┌──────────────────────────────────────────────────────────┐
│              Image Preprocessing & Transforms             │
│   Resize → CenterCrop (224×224) → Normalize (ImageNet)   │
└────────────────────────┬─────────────────────────────────┘
                         │
                         ▼
┌──────────────────────────────────────────────────────────┐
│           EfficientNet-B2 (NoisyStudent) Backbone         │
│              Feature Extraction (1408-d)                  │
└────────────────────────┬─────────────────────────────────┘
                         │
                         ▼
┌──────────────────────────────────────────────────────────┐
│              Classification Head                          │
│         Dropout (0.3) → Linear (1408 → 1)                │
│         Sigmoid → Fake Probability [0, 1]                │
└────────────────────────┬─────────────────────────────────┘
                         │
                         ▼
┌──────────────────────────────────────────────────────────┐
│                     OUTPUT                                │
│    prob ≥ 0.7380 → FAKE  |  prob < 0.7380 → REAL        │
└──────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
MLG/
├── Preprocessing/                    # Data preprocessing pipeline
│   ├── extraction/                   # Video → Frame extraction
│   │   ├── dataset_load.py           # Download FaceForensics++ from Kaggle
│   │   ├── extractor.py              # FFmpeg-based frame extractor (every 50th frame)
│   │   └── frame_extr.py             # Parallel frame extraction orchestrator
│   └── Face_Extr/                    # Face cropping from frames
│       ├── Yolo.py                   # Download YOLOv10L-Face weights
│       ├── face.py                   # GPU-accelerated face detection & cropping
│       └── yolov10l-face.pt          # YOLOv10L-Face model weights
│
├── Dataset/                          # Raw extracted frames (before face cropping)
│   ├── train_frames/
│   │   ├── real/                     # Original (authentic) frames
│   │   └── fake/                     # Manipulated (deepfake) frames
│   └── test_frames/
│       ├── real/
│       └── fake/
│
├── Facial_Dataset/                   # Face-cropped dataset (used for training)
│   ├── train_frames/
│   │   ├── real/
│   │   └── fake/
│   └── test_frames/
│       ├── real/
│       └── fake/
│
├── Training/
│   └── train.py                      # Full training script with augmentation & scheduling
│
├── Test/
│   ├── Model_class.py                # DeepfakeNet model class definition
│   ├── eval.py                       # Comprehensive evaluation with metrics & ROC curve
│   ├── te.py                         # Single image inference script
│   └── vedio.py                      # Video-level deepfake detection pipeline
│
├── deepfake_outputs/
│   └── best_model.pt                 # Trained model weights (~30 MB)
│
├── roc_curve.png                     # ROC curve visualization (AUC = 0.9503)
├── frame_probabilities.png           # Frame-level probability plot (video analysis)
├── deepfake.pdf                      # Project report / documentation
├── .gitignore
└── README.md
```

---

## Dataset

### FaceForensics++ (C23 Compression)

This project uses the [FaceForensics++](https://github.com/ondyari/FaceForensics) dataset, specifically the **C23 (light compression)** variant, sourced from Kaggle.

| Split     | Classes              | Description                                    |
|-----------|----------------------|------------------------------------------------|
| **Train** | `real/`, `fake/`     | First 800 videos per category → frame extraction |
| **Test**  | `real/`, `fake/`     | Remaining videos → frame extraction             |

- **Source**: [`xdxd003/ff-c23`](https://www.kaggle.com/datasets/xdxd003/ff-c23) on Kaggle
- **Manipulation types**: Face swap, face reenactment, and other GAN-based methods
- **Frame sampling**: Every 50th frame is extracted to reduce redundancy
- **Face cropping**: YOLOv10L-Face detects and crops faces with 20px padding, resized to 224×224

---

## Pipeline Stages

### Stage 1 — Data Acquisition

Download the FaceForensics++ (C23) dataset from Kaggle:

```bash
python Preprocessing/extraction/dataset_load.py
```

This uses the `kagglehub` library to download and cache the dataset locally.

### Stage 2 — Frame Extraction

Extract frames from raw videos using FFmpeg (every 50th frame):

```bash
python Preprocessing/extraction/frame_extr.py
```

- Uses **multiprocessing** with 12 parallel workers for efficient extraction
- First 800 videos per category go to `train_frames/`, the rest to `test_frames/`
- Frames are organized into `real/` and `fake/` subdirectories

### Stage 3 — Face Extraction

Detect and crop faces from extracted frames using YOLOv10L-Face:

```bash
# Download YOLOv10L-Face weights (one-time setup)
python Preprocessing/Face_Extr/Yolo.py

# Run GPU-accelerated face extraction
python Preprocessing/Face_Extr/face.py
```

- **GPU inference** for YOLO face detection (runs on `cuda:0`)
- **CPU multiprocessing** (4 workers) for parallel image cropping and saving
- Faces are padded by 20px and resized to **224×224** pixels
- Output is saved to `Facial_Dataset/` mirroring the `Dataset/` directory structure

### Stage 4 — Model Training

Train the EfficientNet-B2 deepfake classifier:

```bash
python Training/train.py
```

#### Training Configuration

| Parameter               | Value                         |
|-------------------------|-------------------------------|
| Backbone                | `tf_efficientnet_b2_ns`       |
| Input Resolution        | 224 × 224                     |
| Batch Size              | 16                            |
| Epochs                  | 20                            |
| Optimizer               | AdamW                         |
| Learning Rate           | 3e-4                          |
| Weight Decay            | 1e-4                          |
| LR Schedule             | Warmup (2 epochs) + Cosine    |
| Label Smoothing         | 0.05                          |
| Dropout                 | 0.3                           |
| Mixed Precision (AMP)   | ✅ Enabled                    |
| Balanced Sampler        | ✅ WeightedRandomSampler      |

#### Data Augmentation (Training)

| Augmentation          | Details                                       |
|-----------------------|-----------------------------------------------|
| RandomResizedCrop     | Scale: 0.85 – 1.0                             |
| RandomHorizontalFlip  | p = 0.5                                        |
| ColorJitter           | Brightness, contrast, saturation, hue          |
| GaussianBlur          | Kernel: 3, σ: 0.1 – 1.5                       |
| JPEG Compression      | Quality: 30 – 95, p = 0.7 (robustness to artifacts) |
| Gaussian Noise        | σ: 2 – 10, p = 0.4                            |
| ImageNet Normalization| Mean: (0.485, 0.456, 0.406), Std: (0.229, 0.224, 0.225) |

> The JPEG compression and Gaussian noise augmentations are particularly important for deepfake detection, as they simulate real-world image degradation that manipulated images often undergo during distribution on social media.

### Stage 5 — Evaluation

Run comprehensive evaluation on the test set:

```bash
cd Test
python eval.py
```

Generates:
- **Metrics**: AUC, Accuracy, Precision, Recall, F1-score
- **Confusion Matrix** and **Classification Report**
- **ROC Curve** saved as `roc_curve.png`
- **Optimal Threshold** via Youden's J statistic

### Stage 6 — Inference

#### Single Image Prediction

```bash
cd Test
python te.py
# Enter the path to your image when prompted
```

#### Full Video Analysis

```bash
cd Test
python vedio.py
```

The video pipeline:
1. **Extracts all frames** from the video using FFmpeg
2. **Detects faces** in each frame using YOLOv10L-Face
3. **Classifies each face** using the trained DeepfakeNet
4. **Aggregates probabilities** across all frames (multi-face averaging per frame)
5. **Outputs final verdict**: REAL or FAKE based on the mean probability
6. **Generates a plot** of frame-level probabilities (`frame_probabilities.png`)
7. **Cleans up** temporary extracted frames

---

## Results

### Evaluation Metrics

| Metric          | Score    |
|-----------------|----------|
| **AUC**         | 0.9503   |
| **Optimal Threshold** | 0.7380 |

### ROC Curve

<p align="center">
  <img src="roc_curve.png" alt="ROC Curve - AUC = 0.9503" width="500"/>
</p>

### Video-Level Frame Probability Analysis

<p align="center">
  <img src="frame_probabilities.png" alt="Frame Index vs. Deepfake Probability" width="600"/>
</p>

The plot shows per-frame fake probability with the optimal threshold (0.738) marked as a dashed blue line. The video-level verdict is determined by averaging all frame probabilities.

---

## Installation

### Prerequisites

- **Python** ≥ 3.8
- **CUDA-capable GPU** (recommended; CPU fallback available)
- **FFmpeg** installed and available in PATH

### Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/<your-username>/deepfake-detection.git
   cd deepfake-detection
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv venv
   
   # Windows
   venv\Scripts\activate
   
   # Linux/macOS
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
   pip install timm numpy pillow tqdm scikit-learn matplotlib opencv-python ultralytics kagglehub
   ```

4. **Download YOLOv10L-Face weights** (for face extraction and video inference):
   ```bash
   python Preprocessing/Face_Extr/Yolo.py
   ```

### Dependencies

| Package          | Purpose                                      |
|------------------|----------------------------------------------|
| `torch`          | Deep learning framework                      |
| `torchvision`    | Image transforms and pretrained models       |
| `timm`           | EfficientNet-B2 NoisyStudent backbone        |
| `ultralytics`    | YOLOv10 face detection                       |
| `opencv-python`  | Image/video I/O and processing               |
| `numpy`          | Numerical operations                         |
| `Pillow`         | Image loading and augmentation               |
| `scikit-learn`   | Evaluation metrics (AUC, F1, confusion matrix)|
| `matplotlib`     | Visualization (ROC curve, probability plots) |
| `tqdm`           | Progress bars                                |
| `kagglehub`      | Dataset downloading from Kaggle              |
| `ffmpeg`         | Video frame extraction (system dependency)   |

---

## Usage

### Quick Start — Predict on a Single Image

```python
from Test.Model_class import DeepfakeNet
import torch
from torchvision import transforms as T
from PIL import Image

# Load model
device = "cuda" if torch.cuda.is_available() else "cpu"
model = DeepfakeNet("tf_efficientnet_b2_ns", dropout=0.3).to(device)
model.load_state_dict(torch.load("deepfake_outputs/best_model.pt", map_location=device))
model.eval()

# Preprocess
transform = T.Compose([
    T.Resize(246),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])

img = Image.open("path/to/face_image.jpg").convert("RGB")
x = transform(img).unsqueeze(0).to(device)

# Predict
with torch.no_grad():
    prob_fake = torch.sigmoid(model(x)).item()

label = "FAKE" if prob_fake >= 0.7380 else "REAL"
print(f"Probability (Fake): {prob_fake:.4f} → {label}")
```

### Full Pipeline — From Raw Data to Trained Model

```bash
# 1. Download dataset
python Preprocessing/extraction/dataset_load.py

# 2. Extract frames from videos
python Preprocessing/extraction/frame_extr.py

# 3. Extract faces from frames
python Preprocessing/Face_Extr/Yolo.py    # Download YOLO weights
python Preprocessing/Face_Extr/face.py     # Run face extraction

# 4. Train the model
python Training/train.py

# 5. Evaluate
cd Test && python eval.py

# 6. Run inference
python te.py       # Single image
python vedio.py    # Full video
```

---

## Configuration

Key configurations can be modified in the respective scripts:

### Training (`Training/train.py`)

```python
@dataclass
class CFG:
    data_root = "path/to/Facial_Dataset"
    image_size = 224
    batch_size = 16
    epochs = 20
    lr = 3e-4
    model_name = "tf_efficientnet_b2_ns"
    mixed_precision = True
    # ... see train.py for full config
```

### Video Inference (`Test/vedio.py`)

```python
VIDEO_PATH = "path/to/input_video.mp4"
MODEL_PATH = "path/to/best_model.pt"
YOLO_MODEL_PATH = "path/to/yolov10l-face.pt"
THRESHOLD = 0.7380
```

---

## Technologies Used

| Category          | Technology                                |
|-------------------|-------------------------------------------|
| Framework         | PyTorch                                   |
| Backbone          | EfficientNet-B2 NoisyStudent (`timm`)     |
| Face Detection    | YOLOv10L-Face (`ultralytics`)             |
| Video Processing  | FFmpeg, OpenCV                            |
| Dataset           | FaceForensics++ C23                       |
| Optimization      | AdamW, Cosine Annealing with Warmup, AMP  |
| Evaluation        | scikit-learn, matplotlib                  |

---

## References

1. **FaceForensics++**: Rössler, A., et al. "FaceForensics++: Learning to Detect Manipulated Facial Images." *ICCV 2019*.
2. **EfficientNet**: Tan, M., & Le, Q. "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks." *ICML 2019*.
3. **NoisyStudent**: Xie, Q., et al. "Self-Training with Noisy Student Improves ImageNet Classification." *CVPR 2020*.
4. **YOLOv10-Face**: YapaLab, "YOLOv10 Face Detection." [GitHub](https://github.com/YapaLab/yolo-face).

---

## License

This project is developed for academic/educational purposes as part of a 5th Semester college project.

---

<p align="center">
  <i>Built with ❤️ using PyTorch & EfficientNet</i>
</p>
