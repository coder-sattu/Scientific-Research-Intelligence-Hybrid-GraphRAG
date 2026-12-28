"""Print the hardware the backend will use with the current .env (no server needed).

    python -m scripts.check_hardware
"""
from __future__ import annotations

import json

from app.core.hardware import HardwareConfigurationError
from app.services.hardware_service import hardware_status

if __name__ == "__main__":
    try:
        print(json.dumps({k: v for k, v in hardware_status().items() if k != "models"}, indent=2))
    except HardwareConfigurationError as exc:
        print(f"CONFIGURATION ERROR: {exc}")
        raise SystemExit(1)
