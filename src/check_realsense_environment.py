from __future__ import annotations

import platform
import sys
from pathlib import Path

import pyrealsense2 as rs


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = PROJECT_ROOT / "tools" / "realsense" / "v2.56.5"


def main() -> int:
    viewer = TOOLS_DIR / "Intel.RealSense.Viewer.exe"
    enumerator = TOOLS_DIR / "rs-enumerate-devices.exe"
    devices = list(rs.context().query_devices())

    print(f"Python: {sys.version.split()[0]} ({platform.architecture()[0]})")
    print(f"pyrealsense2 API: {rs.__name__}")
    print(f"Viewer: {'OK' if viewer.is_file() else 'MISSING'} - {viewer}")
    print(f"Enumerator: {'OK' if enumerator.is_file() else 'MISSING'} - {enumerator}")
    print(f"Connected RealSense devices: {len(devices)}")

    for index, device in enumerate(devices, start=1):
        def info(key: rs.camera_info) -> str:
            return device.get_info(key) if device.supports(key) else "unknown"

        print(
            f"  [{index}] {info(rs.camera_info.name)} | "
            f"serial={info(rs.camera_info.serial_number)} | "
            f"firmware={info(rs.camera_info.firmware_version)}"
        )

    if not viewer.is_file() or not enumerator.is_file():
        return 1
    if not devices:
        print("Environment is ready; connect the camera by USB 3 to run the hardware check.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
