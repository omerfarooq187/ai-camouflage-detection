"""FastAPI application entrypoint."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from src.api.routes import router as api_router
from src.config import PROJECT_ROOT, settings

WEB_DIR = PROJECT_ROOT / "web"

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Phase 1 (50% Design Phase) Software Prototype for AI-Based Camouflage Detection "
        "combining YOLOv8 vision, CLAHE camouflage enhancement, ByteTrack tracking, and "
        "RGB-Thermal sensor fusion."
    ),
)

app.mount("/static", StaticFiles(directory=str(WEB_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(WEB_DIR / "templates"))
app.include_router(api_router)


@app.get("/", response_class=HTMLResponse)
def dashboard(request: Request) -> HTMLResponse:
    """Serve the tactical operator surveillance dashboard."""
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "app_name": settings.app_name,
            "app_version": settings.app_version,
            "edge_device": settings.edge_device,
            "thermal_sensor": settings.thermal_sensor,
        },
    )
