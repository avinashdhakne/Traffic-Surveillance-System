<div align="center">

# 🚦 Traffic Surveillance & Abnormality Detection System

**Real-time detection of people, vehicles, weapons and fire in live CCTV / webcam feeds — powered by a custom-trained YOLOv5 model and served through a Flask web dashboard.**

[![Python](https://img.shields.io/badge/Python-3.7%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.13-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![YOLOv5](https://img.shields.io/badge/YOLOv5-Ultralytics-00FFFF)](https://github.com/ultralytics/yolov5)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.6-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![Flask](https://img.shields.io/badge/Flask-2.2-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![Google Colab](https://img.shields.io/badge/Trained%20on-Google%20Colab-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)

[Overview](#-overview) •
[Features](#-features) •
[Architecture](#-architecture) •
[Dataset](#-dataset) •
[Training & Results](#-training--results) •
[Getting Started](#-getting-started) •
[Roadmap](#-roadmap)

</div>

---

## 📌 Overview

Road incidents escalate in minutes, but CCTV networks are usually watched by too few people to catch them early. This project explores how **computer vision can act as an always-on second pair of eyes**: every frame from a camera is passed through an object detector, and anything abnormal is highlighted on a live dashboard so the right authority can react sooner.

The system detects **4 classes** of objects:

| Class | Why it matters on the road |
|---|---|
| 🧍 **Person** | Pedestrians on carriageways, crowding, people near an incident |
| 🚗 **Vehicle** | Traffic presence and density |
| 🔫 **Weapon** | Armed threats, road rage, robbery |
| 🔥 **Fire** | Vehicle fires and accident aftermath |

The project covers the full ML lifecycle end to end: **data collection → annotation conversion → dataset merging and cleaning → model training on GPU → real-time inference → web delivery.**

## ✨ Features

- **Custom object detector**: YOLOv5s fine-tuned from COCO-pretrained weights on a merged dataset of 4 classes.
- **Two live input modes**:
  - 💻 **Webcam**: uses the local camera (`source=0`).
  - 📹 **IP / CCTV camera**: any HTTP/RTSP stream, shown side by side as *raw* versus *processed* footage.
- **Low-latency browser streaming**: annotated frames are JPEG-encoded and pushed as an MJPEG (`multipart/x-mixed-replace`) stream, so it plays in any browser with no plugins or WebSockets.
- **Detection dashboard**: counters for Person, Weapon, Vehicle and Fire under the video feed.
- **Many input sources**: the inference engine accepts images, videos, folders, YouTube links and RTSP/RTMP/HTTP streams.
- **Portable model**: YOLOv5 export tooling is included (ONNX, TorchScript, OpenVINO, TensorRT, CoreML, TFLite) for edge deployment.
- **Reproducible pipeline**: both the data and training notebooks run in one click on Google Colab.

## 🧠 Architecture

```mermaid
flowchart LR
    subgraph Input
        A1[💻 Webcam]
        A2[📹 IP / CCTV Camera<br/>HTTP · RTSP]
    end

    subgraph Backend["Flask Backend (app.py)"]
        B1[LoadStreams<br/>frame grabber]
        B2[Pre-processing<br/>letterbox · normalize]
        B3[YOLOv5s<br/>DetectMultiBackend]
        B4[Non-Max<br/>Suppression]
        B5[Annotator<br/>boxes + labels]
        B6[JPEG encode<br/>MJPEG generator]
    end

    subgraph Frontend["Browser Dashboard"]
        C1[Live processed feed]
        C2[Detection counters]
    end

    A1 --> B1
    A2 --> B1
    B1 --> B2 --> B3 --> B4 --> B5 --> B6 --> C1
    B4 --> C2
```

### Web routes

| Route | Description |
|---|---|
| `/` | Landing page with **Start Webcam** and **Open CCTV** actions |
| `/webcam` | Dashboard showing the processed webcam feed and counters |
| `/camera` | MJPEG stream of the YOLOv5-annotated webcam frames |
| `/stream` | Side-by-side dashboard with the raw CCTV feed and the processed feed |
| `/submit` | MJPEG stream of the YOLOv5-annotated IP camera frames |

## 📊 Dataset

The training data combines a public dataset with a manually annotated one, because public datasets have very little labelled data for fire on roads.

```mermaid
flowchart TD
    A[Google Open Images V4<br/>via OIDv4 ToolKit] -->|Person · Weapon · Vehicle| B[Convert OID bbox CSV<br/>→ YOLO txt format]
    C[Manually annotated<br/>Fire / Vehicle-on-fire images] -->|Fire| D[Fix label file names<br/>& remove orphan files]
    B --> E[Merged 4-class dataset]
    D --> E
    E --> F[YOLOv5 training]
```

| Source | Classes | Train | Validation | Test |
|---|---|---:|---:|---:|
| [Google Open Images V4](https://storage.googleapis.com/openimages/web/index.html) (via [OIDv4 ToolKit](https://github.com/EscVM/OIDv4_ToolKit)) | Person, Weapon, Vehicle | 3,511 | 297 | 291 |
| Custom-annotated fire images | Fire | 813 | 49 | — |
| **Total** | **4 classes** | **4,324** | **346** | **291** |

**Pre-processing steps** (see [`1_Google_Open_Image_Dataset_Import_OIDV4.ipynb`](1_Google_Open_Image_Dataset_Import_OIDV4.ipynb)):
1. Map class names to Open Images label IDs (`/m/01g317` Person, `/m/083kb` Weapon, `/m/07yv9` Vehicle).
2. Filter the bounding-box annotation CSVs down to those classes.
3. Convert `XMin/XMax/YMin/YMax` corners into YOLO's normalized `class x_center y_center width height` format.
4. Check that every image has exactly one matching label file.

## 🏋️ Training & Results

Training was done in [`2_Model_building_YOLOV5.ipynb`](2_Model_building_YOLOV5.ipynb) on Google Colab.

| Setting | Value |
|---|---|
| Base model | YOLOv5s (COCO-pretrained, transfer learning) |
| Parameters | ~7.0 M (213 layers) |
| Input size | 640 × 640 |
| Batch size | 60 |
| Epochs | 50 |
| Hardware | NVIDIA Tesla T4 (16 GB) |
| Final weights | 14.5 MB (`best.pt`) |

**Validation results** (346 images, 807 labelled objects):

| Class | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|
| 🔥 Fire | 0.660 | 0.541 | **0.589** | 0.253 |
| 🧍 Person | 0.345 | 0.564 | 0.316 | 0.173 |
| 🔫 Weapon | 0.196 | 0.268 | 0.116 | 0.035 |
| 🚗 Vehicle | 0.121 | 0.170 | 0.057 | 0.028 |
| **All** | **0.330** | **0.386** | **0.270** | **0.122** |

**Takeaways**
- **Fire** scores best: the custom, closely annotated dataset clearly pays off.
- **Weapon** and **Vehicle** are the hardest classes. The Open Images labels for them are broad (a "Vehicle" can be a car, a bicycle or a plane), and each class is capped at about 1,000 images.
- This is a solid baseline. The [Roadmap](#-roadmap) lists the next steps for improving accuracy.

## 🚀 Getting Started

### Prerequisites
- Python 3.7 or newer
- A webcam or an IP camera stream (for example, the [IP Webcam](https://play.google.com/store/apps/details?id=com.pas.webcam) Android app)
- *(Optional)* An NVIDIA GPU with CUDA for real-time speeds

### Installation

```bash
git clone https://github.com/avinashdhakne/Traffic-Surveillance-System.git
cd Traffic-Surveillance-System

python -m venv venv
# Windows: venv\Scripts\activate   |   Linux/macOS: source venv/bin/activate

pip install -r requirements.txt
```

### Model weights

By default `app.py` loads `yolov5s.pt`, the standard COCO-pretrained YOLOv5s model, which downloads automatically on first run. To use the custom 4-class model, put your trained `best.pt` in the project root and change the `weights` default in `run()` inside `app.py`:

```python
def run(
        weights=ROOT / 'best.pt',  # custom Person / Weapon / Vehicle / Fire model
        ...
```

### Configure the CCTV stream

The IP camera URL is set in `app.py` (the `/submit` route) and in `templates/index2.html`. Replace it with your own stream URL:

```python
@app.route('/submit')
def submit():
    return Response(run(source="http://<camera-ip>:<port>/videofeed"),
                    mimetype='multipart/x-mixed-replace; boundary=frame')
```

### Run the app

```bash
python app.py
```

Open **http://localhost:5000** and choose **Start Webcam** or **Open CCTV**.

### Run detection from the command line

The bundled YOLOv5 scripts also work on their own:

```bash
# Run detection on a video, image, folder or stream
python detect.py --weights best.pt --img 640 --conf 0.25 --source path/to/video.mp4

# Re-train on your own dataset
python train.py --img 640 --batch 60 --epochs 50 --data your_data.yaml --weights yolov5s.pt

# Export for edge deployment
python export.py --weights best.pt --include onnx tflite
```

### Reproduce training on Colab

| Step | Notebook |
|---|---|
| 1. Download and convert the dataset | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/avinashdhakne/Traffic-Surveillance-System/blob/main/1_Google_Open_Image_Dataset_Import_OIDV4.ipynb) |
| 2. Merge the data and train YOLOv5 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/avinashdhakne/Traffic-Surveillance-System/blob/main/2_Model_building_YOLOV5.ipynb) |

## 📁 Project Structure

```text
Traffic-Surveillance-System/
├── app.py                                        # Flask app: routes + streaming YOLOv5 inference
├── templates/
│   ├── index1.html                               # Landing page
│   ├── index.html                                # Webcam dashboard
│   └── index2.html                               # CCTV raw vs. processed dashboard
├── static/css/style.css                          # Dashboard styling
├── 1_Google_Open_Image_Dataset_Import_OIDV4.ipynb  # Data collection & YOLO label conversion
├── 2_Model_building_YOLOV5.ipynb                 # Dataset merging, cleaning & training
├── models/                                       # YOLOv5 model definitions (yolov5n/s/m/l/x …)
├── utils/                                        # YOLOv5 utilities (datasets, NMS, plotting, metrics)
├── data/                                         # Dataset configs & hyper-parameters
├── detect.py · train.py · val.py · export.py     # YOLOv5 CLI scripts
├── requirements.txt
└── Dockerfile
```

## 🛠️ Tech Stack

| Layer | Tools |
|---|---|
| **Deep learning** | PyTorch, YOLOv5 (Ultralytics) |
| **Computer vision** | OpenCV, NumPy, Pillow |
| **Data engineering** | Pandas, OIDv4 ToolKit, Google Open Images |
| **Backend** | Flask, Werkzeug, Jinja2 |
| **Frontend** | HTML5, CSS3, Bootstrap 3, jQuery |
| **Training infrastructure** | Google Colab (Tesla T4 GPU), Google Drive |

## 🗺️ Roadmap

- [ ] Improve Weapon and Vehicle accuracy with more data, finer vehicle sub-classes and longer training on larger YOLOv5 variants (`m`/`l`).
- [ ] Wire the Weapon, Vehicle and Fire dashboard counters to live per-class detections (only Person is tracked today).
- [ ] Push live counter updates to the browser with Server-Sent Events or WebSockets.
- [ ] Send alerts (SMS, email or webhook) to authorities when a weapon or fire is detected.
- [ ] Let users enter the CCTV URL from the UI instead of hard-coding it.
- [ ] Add a Docker image for one-command deployment and publish the trained weights as a release asset.
- [ ] Add accident detection and vehicle tracking (for example, DeepSORT) for traffic analytics.

## 🤝 Contributing

Contributions, issues and feature requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m "Add amazing feature"`)
4. Push the branch and open a Pull Request

## 🙏 Acknowledgements

- [Ultralytics YOLOv5](https://github.com/ultralytics/yolov5): the detection framework this project is built on
- [Google Open Images Dataset](https://storage.googleapis.com/openimages/web/index.html) and [OIDv4 ToolKit](https://github.com/EscVM/OIDv4_ToolKit)
- [Google Colab](https://colab.research.google.com/) for free GPU compute

## 📄 License

This project is licensed under the **GNU GPL v3.0**, in line with the YOLOv5 codebase it builds on. See [LICENSE](LICENSE) for details.

## 👤 Author

**Avinash Dhakne**

[![GitHub](https://img.shields.io/badge/GitHub-avinashdhakne-181717?logo=github)](https://github.com/avinashdhakne)

<div align="center">

⭐ If you found this project interesting, consider giving it a star!

</div>
