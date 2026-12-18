"""Hardware Abstraction Layer (Phase 1 Simulation -> Phase 2 Edge Deployment).

Provides a clean interface between the AI detection engine and physical hardware:
- Edge Computer: Raspberry Pi 5 (or Jetson Nano/Orin)
- RGB Sensor: Sony IMX219 (CSI interface)
- Thermal Sensor: MLX90640 32x24 IR array (I2C interface)
- Alert Actuator: 5V Active Buzzer driven via GPIO + 2N2222 transistor
- Mobility Platform (optional): 4WD Rover Chassis + L298N Motor Driver + HC-SR04 Ultrasonic

During the Design Phase (50% milestone), this runs in `simulation` mode so the
full software stack can be demonstrated on a laptop without physical hardware.
"""

from __future__ import annotations

import platform
from datetime import datetime, timezone
from typing import Any

from src.config import settings


class HardwareController:
    """Manages sensor telemetry and alert actuation (simulated in Phase 1)."""

    def __init__(self) -> None:
        self.mode = settings.hardware_mode
        self.buzzer_active = False
        self.last_alert_at: str | None = None
        self.alert_count = 0

    def trigger_alert(self, target_count: int) -> dict[str, Any]:
        """Trigger audio/GPIO alert when a camouflaged target is detected."""
        self.buzzer_active = target_count > 0
        if self.buzzer_active:
            self.alert_count += 1
            self.last_alert_at = datetime.now(timezone.utc).isoformat()
            # Phase 2 hook: GPIO.output(BUZZER_PIN, GPIO.HIGH)
        return {
            "buzzer_active": self.buzzer_active,
            "gpio_pin": "GPIO18 (Simulated)" if self.mode == "simulation" else "GPIO18",
            "alert_count": self.alert_count,
            "last_alert_at": self.last_alert_at,
        }

    def get_status(self) -> dict[str, Any]:
        """Return structured hardware readiness & telemetry info for the dashboard."""
        is_sim = self.mode == "simulation"
        return {
            "mode": self.mode,
            "host_os": f"{platform.system()} {platform.release()}",
            "target_edge_device": settings.edge_device,
            "phase": "Phase 1 — Software & AI Prototype (50% Milestone)",
            "components": [
                {
                    "name": "Edge Compute Unit",
                    "spec": settings.edge_device,
                    "interface": "Local CPU / ONNX-ready",
                    "status": "SIMULATED (Host PC)" if is_sim else "ONLINE",
                },
                {
                    "name": "RGB Vision Sensor",
                    "spec": settings.rgb_camera,
                    "interface": "CSI / USB Webcam",
                    "status": "READY (Webcam / File)" if is_sim else "ONLINE",
                },
                {
                    "name": "Thermal IR Array",
                    "spec": settings.thermal_sensor,
                    "interface": "I2C (SDA/SCL)",
                    "status": "SIMULATED / FILE INPUT" if is_sim else "ONLINE",
                },
                {
                    "name": "Audio Alarm Buzzer",
                    "spec": "5V Active Buzzer (2N2222 Driver)",
                    "interface": "GPIO18",
                    "status": "WEB AUDIO SIM" if is_sim else "ARMED",
                },
                {
                    "name": "Autonomous Rover Base",
                    "spec": "4WD Chassis + L298N + HC-SR04",
                    "interface": "GPIO / PWM",
                    "status": "PHASE 2 PENDING",
                },
            ],
            "buzzer_active": self.buzzer_active,
            "alert_count": self.alert_count,
            "last_alert_at": self.last_alert_at,
        }


hardware_controller = HardwareController()
