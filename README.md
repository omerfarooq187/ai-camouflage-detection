# AI-Based Camouflage Detection System (FYP — Phase 1 Software Prototype)

**Institute:** Dr. A. Q. Khan Institute of Computer Science & Information Technology (KICSIT), Campus of IST  
**Milestone:** Design Phase / 50% Software Deliverable  

This repository contains the complete **Phase 1 Software & AI System** for detecting, tracking, and alerting on camouflaged targets using **YOLOv8**, **CLAHE camouflage contrast enhancement**, **ByteTrack target tracking**, and **RGB + Thermal sensor fusion** — ready to demo on any laptop today and deploy onto a **Raspberry Pi 5 + Sony IMX219 + MLX90640** in Phase 2.

---

## Project Structure

```text
ai-camouflage-detection/
├── run.py                          # Single-command server launcher
├── requirements.txt                # Python dependencies
├── .env.example                    # Configuration template
├── src/
│   ├── config.py                   # Pydantic runtime settings
│   ├── core/
│   │   ├── preprocessing.py        # CLAHE contrast enhancement, texture anomaly map, camouflage score
│   │   ├── fusion.py               # Dual RGB + Thermal (MLX90640) fusion & hotspot detection
│   │   └── detector.py             # YOLOv8 + ByteTrack inference engine & tactical HUD
│   ├── hardware/
│   │   └── interface.py            # Hardware abstraction layer (Phase 1 simulation -> Phase 2 GPIO/I2C)
│   ├── utils/
│   │   └── logger.py               # Thread-safe event logger + CSV export
│   └── api/
│       ├── main.py                 # FastAPI app & static/template mounting
│       └── routes.py               # Image, Fusion, Video, Live Webcam, Logs & Hardware APIs
├── web/
│   ├── templates/index.html        # Dark tactical operator surveillance dashboard
│   └── static/{css,js}/            # Styling, live webcam streaming & Web Audio buzzer alarm
├── training/
│   ├── train_camouflage.py         # CLI fine-tuning script (+ ONNX export)
│   └── Camouflage_YOLOv8_Training.ipynb  # Google Colab training notebook
├── models/                         # Place yolov8n.pt or custom fine-tuned best.pt here
├── data/                           # Runtime logs, samples, and processed video outputs
└── tests/
    └── test_api.py                 # Pytest automated test suite
```

---

## Quick Start

### 1. Activate Virtual Environment
```bash
cd ~/projects/ai-camouflage-detection
source .venv/bin/activate
```
*(On Windows: `.venv\Scripts\activate`)*

### 2. Launch the Operator Dashboard
```bash
python run.py
```
Open your browser at: **http://127.0.0.1:8000**

*(On first inference, Ultralytics automatically downloads `yolov8n.pt` into `models/yolov8n.pt` if not already present.)*

### 3. Run Automated Tests
```bash
pytest -v
```

---

## Key Features for Design Phase Demo (50% Milestone)

1. **Image Inspection Mode:** Side-by-side *Original vs. AI Detected vs. Texture Anomaly Map*, plus a quantitative **Camouflage Blending Index (%)** for every detected target.
2. **RGB + Thermal Fusion Mode:** Accepts a real thermal frame (e.g., 32×24 MLX90640 or FLIR image) and performs bicubic upscaling, weighted alpha-fusion, and hotspot cross-validation — or synthesizes a simulated IR feed when no thermal hardware is attached.
3. **Video Tracking Mode:** Processes uploaded video clips with YOLOv8 + ByteTrack persistent Target IDs and exports an annotated MP4.
4. **Live Webcam Mode:** Real-time browser camera feed with live FPS readout and simulated audio buzzer alarm.
5. **Audit Logging & Hardware Readiness:** Persistent CSV detection logs and a Phase-2 hardware abstraction interface ready for Raspberry Pi 5 GPIO/I2C integration.

---

## Using Custom Fine-Tuned Camouflage Weights

1. Open `training/Camouflage_YOLOv8_Training.ipynb` in Google Colab (T4 GPU) and train on your Roboflow / COD10K camouflage dataset.
2. Copy the trained `best.pt` file into `models/best.pt`.
3. Create a `.env` file (from `.env.example`) and set:
   ```env
   MODEL_PATH=models/best.pt
   ```
