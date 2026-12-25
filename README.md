# AI-Based Camouflage Detection System

**Institute:** Dr. A. Q. Khan Institute of Computer Science & Information Technology (KICSIT), Campus of IST  
**Phase:** Phase 1 — Software & AI Prototype (50% Design Phase Milestone)

A Python web application for detecting and tracking camouflaged targets using **YOLOv8**, **CLAHE contrast enhancement**, **CIE-LAB camouflage scoring**, **ByteTrack multi-frame tracking**, and **RGB + Thermal sensor fusion**. Built to run on a standard laptop for Phase 1 demos and deploy to a **Raspberry Pi 5 + Sony IMX219 + MLX90640** in Phase 2.

---

## Features

- **Image Detection:** Upload an image to run YOLOv8 + CLAHE contrast enhancement, compute a Camouflage Blending Score for each target, and view an edge/texture discontinuity map.
- **RGB + Thermal Fusion:** Combine a normal RGB photo with a real thermal image (e.g., 32x24 MLX90640 or FLIR IR) to cross-validate targets and flag concealed thermal hotspots. Works with simulated thermal visualization when no IR sensor is connected.
- **Video Tracking:** Upload an MP4/AVI/MOV video to track moving targets with persistent IDs using ByteTrack and download the annotated MP4.
- **Live Webcam:** Run real-time detection and tracking from your laptop camera with a browser audio alert.
- **Logging & Phase-2 Hardware Interface:** Automatically saves detection events to `data/logs/detections.csv` (with CSV export) and exposes a hardware abstraction layer (`src/hardware/interface.py`) ready for Raspberry Pi GPIO/I2C integration.

---

## Prerequisites

- **Python 3.11 or 3.12 (64-bit recommended)** ([python.org](https://www.python.org/downloads/))
- **Git** ([git-scm.com](https://git-scm.com/))
- Internet connection on first run (to install packages and auto-download `yolov8n.pt`, ~6 MB)
- Optional: A webcam (for the Live Webcam tab)

---

## Setup & Installation

### Option A: Linux

```bash
# 1. Clone the repository
git clone https://github.com/omerfarooq187/ai-camouflage-detection.git
cd ai-camouflage-detection

# 2. Create a Python virtual environment
python3 -m venv .venv

# 3. Activate the virtual environment
source .venv/bin/activate

# 4. Upgrade pip and install CPU PyTorch + app packages
pip install --upgrade pip
pip install torch==2.16.0+cpu torchvision==0.29.2+cpu --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### Option B: Windows (PowerShell)

```powershell
# 1. Clone the repository
git clone https://github.com/omerfarooq187/ai-camouflage-detection.git
cd ai-camouflage-detection

# 2. Create a Python virtual environment
python -m venv .venv

# 3. Activate the virtual environment
.venv\Scripts\Activate.ps1

# 4. Upgrade pip and install CPU PyTorch + app packages
python -m pip install --upgrade pip
pip install torch==2.16.0+cpu torchvision==0.29.2+cpu --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### Option C: macOS

```bash
git clone https://github.com/omerfarooq187/ai-camouflage-detection.git
cd ai-camouflage-detection
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch torchvision
pip install -r requirements.txt
```

> **Windows PowerShell note:** If `.venv\Scripts\Activate.ps1` says script execution is disabled, run:
> ```powershell
> Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
> ```
> Or use Command Prompt (`cmd`) instead and activate with `.venv\Scripts\activate.bat`.

> **PyTorch version / GPU note:**
> - On **Linux/Windows CPU** with a different Python version (e.g., Python 3.10), omit the pinned version numbers to let pip pick the compatible CPU build:
>   `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`
> - On **NVIDIA CUDA GPU**, skip the `--index-url .../cpu` line and just run `pip install -r requirements.txt`.

---

## How to Run the Application

1. Make sure your virtual environment is activated (you should see `(.venv)` at the start of your terminal prompt).
2. Start the server:
   ```bash
   python run.py
   ```
3. Open your web browser and go to:
   ```text
   http://127.0.0.1:8000
   ```
4. To stop the server, press `Ctrl + C` in the terminal.

> **First run note:** The very first time you run detection, Ultralytics automatically downloads `yolov8n.pt` (~6 MB) into the `models/` folder. After that, the app works completely offline.

---

## Useful Commands

| Task | Command |
| :--- | :--- |
| Start web app | `python run.py` |
| Start with auto-reload (development) | `uvicorn src.api.main:app --reload --port 8000` |
| Run on a different port (e.g. 8080) | `APP_PORT=8080 python run.py` *(Linux/macOS)* |
| Run automated test suite | `pytest -v` |
| Train YOLOv8 on a custom dataset | `python training/train_camouflage.py --data path/to/data.yaml --epochs 50 --export-onnx` |
| Deactivate virtual environment | `deactivate` |

---

## Configuration (`.env`)

Copy `.env.example` to `.env` if you want to customize settings without editing code:

```bash
cp .env.example .env
```

Available options in `.env`:

```env
APP_HOST=0.0.0.0
APP_PORT=8000
MODEL_PATH=models/yolov8n.pt
CONFIDENCE_THRESHOLD=0.30
IOU_THRESHOLD=0.45
HARDWARE_MODE=simulation
THERMAL_SENSOR=MLX90640 (32x24 I2C)
EDGE_DEVICE=Raspberry Pi 5
```

---

## Dashboard UI Guide

- **Header Bar:** Displays project name, live status badge (`Idle` or `Detected (N)`), and the **Alert Sound** toggle (plays a beep in the browser when a target is detected, simulating the Phase 2 buzzer).
- **Settings Bar:**
  - **Confidence (`0.10–0.90`):** Minimum AI certainty required to show a detection. Lower = catches more subtle targets; higher = fewer false alarms.
  - **Thermal Blend (`0.05–0.90`):** Weight of the thermal heatmap blended over the RGB photo.
  - **Contrast Enhance (CLAHE):** Boosts local contrast in LAB color space before inference to make low-contrast camouflaged shapes stand out.
  - **Relevant Targets Only:** Filters detections to people, vehicles, and wildlife. Uncheck to show all 80 COCO classes.
- **Tabs:**
  1. **Image:** Upload a photo → view Original, Detection Output, Edge/Texture Map, and Detected Targets table (with Camouflage Score).
  2. **RGB + Thermal:** Upload an RGB photo + optional Thermal IR image → view RGB, Thermal, Fused Detection Output, and Detected Targets table.
  3. **Video:** Upload an MP4/AVI/MOV clip → runs ByteTrack frame-by-frame (up to 240 frames) and generates a downloadable annotated MP4.
  4. **Webcam:** Streams live camera frames with tracking IDs, live latency/FPS readout, and throttled event logging.
- **Bottom Panels:**
  - **Detection Log:** Recent detection history persisted in `data/logs/detections.csv` with **Export CSV** and **Clear** buttons.
  - **Hardware Status (Phase 2):** Lists the target Raspberry Pi 5, Sony IMX219, MLX90640, 5V Buzzer, and 4WD Rover components and their current integration state.

---

## Training on a Custom Camouflage Dataset

By default, the app uses `models/yolov8n.pt` (pretrained on MS COCO). To specialize it on a camouflage dataset (such as **Roboflow Camouflaged Soldier** or **COD10K**):

1. Open `training/Camouflage_YOLOv8_Training.ipynb` in [Google Colab](https://colab.research.google.com/) and select **Runtime → Change runtime type → T4 GPU**.
2. Plug in your Roboflow dataset or `data.yaml` path and run all cells.
3. Download the resulting `best.pt` file into `models/best.pt`.
4. Set `MODEL_PATH=models/best.pt` in `.env` and restart `python run.py`.

---

## Project Structure

```text
ai-camouflage-detection/
├── run.py                          # Main entrypoint (starts FastAPI + Uvicorn)
├── requirements.txt                # Python dependencies
├── pyproject.toml                  # Project & pytest configuration
├── .env.example                    # Example environment variables
├── src/
│   ├── config.py                   # Settings & priority target classes
│   ├── core/
│   │   ├── preprocessing.py        # CLAHE enhancement, Sobel texture map, CIE-LAB camouflage score
│   │   ├── fusion.py               # RGB + Thermal upscaling, alpha blending & hotspot extraction
│   │   └── detector.py             # YOLOv8 + ByteTrack inference, thermal cross-check & overlay
│   ├── hardware/
│   │   └── interface.py            # Phase 1 simulation / Phase 2 Raspberry Pi GPIO & I2C hooks
│   ├── utils/
│   │   └── logger.py               # Thread-safe CSV logger (synced across restarts)
│   └── api/
│       ├── main.py                 # FastAPI app setup & template serving
│       └── routes.py               # REST endpoints (/api/detect/*, /api/logs, /api/hardware/*)
├── web/
│   ├── templates/index.html        # Clean light-mode web UI
│   └── static/{css,js}/            # Stylesheet & browser camera/upload client
├── training/
│   ├── train_camouflage.py         # Local CLI fine-tuning script
│   └── Camouflage_YOLOv8_Training.ipynb  # Google Colab notebook
├── models/                         # YOLOv8 weights (auto-downloaded on first run)
├── data/                           # Runtime logs (`data/logs/`) and video outputs (`data/uploads/`)
└── tests/
    └── test_api.py                 # Automated pytest verification suite
```

---

## Troubleshooting

- **PyTorch CPU wheel not found:** Make sure you are using **64-bit Python 3.11 or 3.12** (`python --version`) and `--index-url https://download.pytorch.org/whl/cpu` (not `--extra-index-url`). On macOS, install directly from PyPI with `pip install torch torchvision`.
- **Port 8000 already in use:** Stop the other process or run `uvicorn src.api.main:app --port 8001` and open `http://127.0.0.1:8001`.
- **Webcam won't open:** Make sure you opened `http://127.0.0.1:8000` (or `localhost:8000`) — browsers block camera access on non-localhost HTTP addresses. Also ensure no other app (Zoom/Teams/OBS) is using the camera.
- **First detection takes 5–10 seconds:** Ultralytics is downloading `yolov8n.pt` and warming up PyTorch on CPU. Subsequent frames run in ~70–120 ms.
