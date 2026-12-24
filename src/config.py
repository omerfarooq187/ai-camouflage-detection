"""Application configuration powered by Pydantic Settings."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or defaults."""

    app_name: str = "AI-Based Camouflage Detection System"
    app_version: str = "0.5.0-design-phase"
    app_host: str = "0.0.0.0"
    app_port: int = 8000

    # AI Model Settings
    model_path: str = str(PROJECT_ROOT / "models" / "yolov8n.pt")
    confidence_threshold: float = 0.30
    iou_threshold: float = 0.45

    # Target classes relevant to security / search-and-rescue / wildlife monitoring
    # (COCO IDs: 0=person, 1=bicycle, 2=car, 3=motorcycle, 5=bus, 7=truck, 14-23=animals)
    priority_classes: list[str] = [
        "person",
        "bicycle",
        "car",
        "motorcycle",
        "airplane",
        "bus",
        "truck",
        "boat",
        "bird",
        "cat",
        "dog",
        "horse",
        "sheep",
        "cow",
        "elephant",
        "bear",
        "zebra",
        "giraffe",
        "backpack",
        "camouflaged_person",
        "camouflaged_target",
        "soldier",
        "vehicle",
    ]

    # Hardware Abstraction Settings (Phase 2 ready)
    hardware_mode: str = "simulation"  # "simulation" | "raspberry_pi" | "jetson"
    thermal_sensor: str = "MLX90640 (32x24 I2C)"
    rgb_camera: str = "Sony IMX219 (CSI)"
    edge_device: str = "Raspberry Pi 5"

    # Storage Paths
    data_dir: Path = PROJECT_ROOT / "data"
    samples_dir: Path = PROJECT_ROOT / "data" / "samples"
    uploads_dir: Path = PROJECT_ROOT / "data" / "uploads"
    logs_dir: Path = PROJECT_ROOT / "data" / "logs"

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()

# Ensure runtime directories exist
for _dir in (
    settings.data_dir,
    settings.samples_dir,
    settings.uploads_dir,
    settings.logs_dir,
    PROJECT_ROOT / "models",
):
    _dir.mkdir(parents=True, exist_ok=True)
