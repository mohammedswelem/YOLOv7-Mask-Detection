# Face Mask Detection Using YOLOv7

Welcome to the Face Mask Detection project! This repository contains code and resources to train and deploy a face mask detection model using the YOLOv7 architecture.

## Table of Contents
- [Introduction](#introduction)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [License](#license)

## Introduction
This project aims to develop an efficient and accurate face mask detection system. Leveraging the YOLOv7 architecture, the model can detect whether individuals in images, videos, or camera feeds are wearing face masks, making it highly applicable in real-world scenarios such as public health monitoring and security systems.

## Dataset
The model is trained on the Face Mask Detection Dataset in YOLO format. This dataset contains images of people with and without face masks or wearing them incorrectly, annotated for object detection tasks.

## Installation
1. **Clone the repository:**
    ```bash
    git clone https://github.com/MohammedSwelem/yolov7-mask-detection
    cd yolov7-mask-detection
    ```

2. **Install the required dependencies:**

   install [CUDA 11.3](https://developer.nvidia.com/cuda-11.3.0-download-archive)


    ```bash
    pip install -r requirements.txt
    pip install -r pytorch_install.txt
    ```
    
## Usage

### Running Inference on Live Webcam
To perform real-time detection using a webcam:

```bash
python detect.py --source 0 --weights mask-model.pt --conf-thres 0.7 --img-size 640 --view-img --no-trace
```



## License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---
