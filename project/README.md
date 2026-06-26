# OpenCV Module Demonstration Application

A single-file Python application that walks you through **8 core OpenCV (cv2) modules** step-by-step using a real image you choose from your system.

---

## Features at a glance

| Step | OpenCV Module | What it does |
|------|--------------|--------------|
| 1 | *(tkinter)* | Browse & select an image file |
| 2 | `imgcodecs` + `highgui` | Load and display the image |
| 3 | `core` | Print shape / size / dtype |
| 4 | `imgproc` | Grayscale · Gaussian blur · Canny edges |
| 5 | `features2d` | ORB keypoint detection |
| 6 | `objdetect` | Haar cascade face detection |
| 7 | `dnn` | MobileNet-SSD object detection |
| 8 | `videoio` | Live webcam capture |

All intermediate images are saved to the `outputs/` folder automatically.

---

## Project Structure

```
project/
├── main.py            ← single entry point
├── requirements.txt   ← Python dependencies
├── README.md          ← this file
├── models/            ← place model files here (see below)
│   ├── haarcascade_frontalface_default.xml   (optional – auto-detected)
│   ├── MobileNetSSD_deploy.prototxt          (required for DNN step)
│   └── MobileNetSSD_deploy.caffemodel        (required for DNN step)
└── outputs/           ← processed images are written here
    ├── 01_grayscale.png
    ├── 02_blurred.png
    ├── 03_edges.png
    ├── 04_orb_keypoints.png
    ├── 05_face_detection.png
    └── 06_dnn_detection.png
```

---

## Prerequisites

- **Python 3.8 or newer** — <https://www.python.org/downloads/>
- **A webcam** (optional — the webcam step is skipped gracefully if none is found)

---

## Installation

### 1. Clone / download the project

```bash
git clone <repo-url>
cd project
```

### 2. (Recommended) Create a virtual environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** `opencv-contrib-python` bundles all standard + extra modules.  
> Do **not** install `opencv-python` alongside it — they conflict.

---

## Model Files

### Haar Cascade (Face Detection — Step 6)

`opencv-contrib-python` ships the cascade file automatically.  
The application finds it via `cv2.data.haarcascades` at runtime — **no manual download needed**.

If you want to keep a local copy in the `models/` folder:

```
models/haarcascade_frontalface_default.xml
```

Download from the OpenCV GitHub repository:  
<https://github.com/opencv/opencv/blob/master/data/haarcascades/haarcascade_frontalface_default.xml>

---

### MobileNet-SSD (DNN Object Detection — Step 7)

Two files are required. Place both in the `models/` directory:

#### File 1 — Network definition (prototxt)

**Filename:** `MobileNetSSD_deploy.prototxt`

Download (raw file):  
<https://github.com/chuanqi305/MobileNet-SSD/blob/master/MobileNetSSD_deploy.prototxt>

Click **"Raw"** on the GitHub page and save the file as `models/MobileNetSSD_deploy.prototxt`.

#### File 2 — Pre-trained weights (caffemodel)

**Filename:** `MobileNetSSD_deploy.caffemodel`

Download from Google Drive:  
<https://drive.google.com/uc?export=download&id=0B3gersZ2cHIxRm5PMWRoTkdHdHc>

Save the downloaded file as `models/MobileNetSSD_deploy.caffemodel`.

> **Tip:** If the DNN model files are missing the application prints clear  
> download instructions and continues without crashing.

#### Detectable object classes (PASCAL VOC 2007)

`background · aeroplane · bicycle · bird · boat · bottle · bus · car · cat · chair · cow · diningtable · dog · horse · motorbike · person · pottedplant · sheep · sofa · train · tvmonitor`

---

## Running the Application

```bash
python main.py
```

The application guides you through each step interactively:

1. A file-browser dialog opens — select any image (JPG, PNG, BMP, …).
2. **Press any key** in an OpenCV window to advance to the next step.
3. **Press `q`** in the webcam window to stop live capture.
4. Processed images are saved to `outputs/` automatically.

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `ModuleNotFoundError: cv2` | Run `pip install opencv-contrib-python` |
| Webcam not opening | Check camera permissions; try a different device index in `cv2.VideoCapture(1)` |
| DNN step skipped | Download the two MobileNet-SSD files and place them in `models/` |
| `imshow` crashes on headless server | OpenCV requires a display; run locally or use X forwarding |
| Windows: `DLL load failed` | Install the [Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe) |

---

## Dependencies

| Package | Purpose |
|---------|---------|
| `opencv-contrib-python` | All OpenCV modules (core, imgproc, features2d, dnn, …) |
| `numpy` | Array operations underpinning every OpenCV image |

---

## License

This project is released under the **MIT License** — use it freely for learning and experimentation.
