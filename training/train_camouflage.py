"""Reproducible YOLOv8 Fine-Tuning Script for Camouflaged Object Detection.

Usage:
    python training/train_camouflage.py --data path/to/data.yaml --epochs 50 --imgsz 640

Exported weights (`best.pt` or `best.onnx`) can be copied directly to `models/`
and referenced via MODEL_PATH in `.env`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv8 on a camouflage dataset.")
    parser.add_argument(
        "--data",
        type=str,
        required=True,
        help="Path to Roboflow / YOLO dataset YAML file (data.yaml).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="Base YOLOv8 checkpoint (yolov8n.pt recommended for Raspberry Pi 5).",
    )
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size.")
    parser.add_argument(
        "--export-onnx",
        action="store_true",
        help="Also export best weights to ONNX for fast edge CPU inference.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = YOLO(args.model)

    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project="runs/camouflage",
        name="yolov8_camo",
        hsv_h=0.02,
        hsv_s=0.6,
        hsv_v=0.4,
        mosaic=1.0,
        patience=15,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    print(f"\nTraining complete! Best weights saved to: {best_pt}")

    if args.export_onnx and best_pt.exists():
        best_model = YOLO(str(best_pt))
        onnx_path = best_model.export(format="onnx", imgsz=args.imgsz, simplify=True)
        print(f"Exported edge-ready ONNX model to: {onnx_path}")


if __name__ == "__main__":
    main()
