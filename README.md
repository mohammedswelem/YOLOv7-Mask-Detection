# YOLOv7 Face Mask Detection

Real-time face mask detection system built with **YOLOv7**, featuring both a **Flask Web UI** (live webcam inference + image upload testing) and **CLI scripts** for detection, evaluation, and training.

---

## Features

- **3-Class Face Mask Detection**
  - `with_mask` — Mask worn properly
  - `without_mask` — No mask detected
  - `mask_weared_incorrect` — Mask worn improperly
- **Modern Web UI (`app.py`)**
  - Live webcam streaming with real-time bounding boxes, FPS, inference latency (`ms`), and compliance rate
  - Adjustable confidence threshold slider
  - Graceful **no-camera handling** with camera re-scan and **Image Upload** mode so you can test images even without a webcam
- **One-Click Windows Launcher (`run.bat`)**
  - Automatically checks/installs dependencies and opens the Web UI in your browser

---

## Installation

### 1. Clone the Repository
```bash
git clone https://github.com/mohammedswelem/YOLOv7-Mask-Detection.git
cd YOLOv7-Mask-Detection
```

### 2. Quick Launch on Windows
Double-click **`run.bat`** (or run it from terminal). It verifies Python 3.11, installs any missing dependencies (`requirements.txt`, `torchvision`, `flask`), and starts the Web UI at `http://127.0.0.1:5000`.

### 3. Manual Setup
```bash
pip install -r requirements.txt
pip install torch torchvision flask
```
*(Optional, for CUDA 11.3 GPU acceleration: `pip install -r pytorch_install.txt`)*

---

## Usage

### Web Interface
```bash
python app.py
```
Then open `http://127.0.0.1:5000` in your browser.

### Command Line (`detect.py`)
Run real-time inference on your webcam:
```bash
python detect.py --source 0 --weights mask-model.pt --conf-thres 0.7 --img-size 640 --view-img --no-trace
```
Run inference on an image or video file:
```bash
python detect.py --source path/to/image_or_video.mp4 --weights mask-model.pt --conf-thres 0.7 --img-size 640 --no-trace
```

---

## Training Results & Evaluation

### Performance Summary
| Class | mAP@0.5 |
|---|---|
| `with_mask` | **0.969** |
| `without_mask` | **0.857** |
| `mask_weared_incorrect` | **0.818** |
| **All Classes** | **0.881** |

- **Peak F1 Score:** `0.84` (at confidence `0.589`)
- **Peak Precision:** `1.00` (at confidence `0.939`)
- **Max Recall:** `0.97` (at confidence `0.000`)

### Training Metrics
![Training Results](results/results.png)

### Evaluation Curves

| Precision-Recall Curve | F1-Confidence Curve |
| :---: | :---: |
| ![PR Curve](results/PR_curve.png) | ![F1 Curve](results/F1_curve.png) |

| Precision-Confidence Curve | Recall-Confidence Curve |
| :---: | :---: |
| ![Precision Curve](results/P_curve.png) | ![Recall Curve](results/R_curve.png) |

---

## Project Structure

```text
YOLOv7-Mask-Detection/
├── app.py                  # Flask Web UI backend (webcam + image upload)
├── templates/index.html    # Web UI frontend
├── run.bat                 # Windows one-click installer & launcher
├── detect.py               # CLI inference script
├── train.py                # Model training script
├── test.py                 # Model evaluation script
├── mask-model.pt           # Pre-trained face mask detection weights
├── data/mask.yaml          # Dataset class configuration
├── results/                # Training & evaluation plots
├── models/                 # YOLOv7 architecture modules
└── utils/                  # Datasets, metrics, plotting, and helper utilities
```

---

## Author & License

Created by **Mohammed Swelem** — [GitHub Repository](https://github.com/mohammedswelem/YOLOv7-Mask-Detection)

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
