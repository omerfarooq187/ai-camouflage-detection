"""Single-command launcher for the AI-Based Camouflage Detection Dashboard."""

import uvicorn
from src.config import settings


def main() -> None:
    print(f"Starting {settings.app_name} ({settings.app_version})")
    print(f"Open dashboard at: http://127.0.0.1:{settings.app_port}")
    uvicorn.run(
        "src.api.main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=False,
    )


if __name__ == "__main__":
    main()
