#!/usr/bin/env python3
"""Read Linux PCI sysfs for Intel display devices without opening a GPU context."""
import argparse
import json
from pathlib import Path


# Intel Xe KMD supported-hardware table, linked in references/hardware.md.
MODELS = {
    "0xb080": "Arc B390", "0xb082": "Arc B390",
    "0xb084": "Arc B390", "0xb086": "Arc B390",
    "0xe211": "Arc Pro B60", "0xe222": "Arc Pro B65", "0xe223": "Arc Pro B70",
}


def read(path):
    try:
        return path.read_text().strip()
    except OSError:
        return None


def inventory(root):
    devices = []
    for dev in sorted(root.iterdir()):
        if read(dev / "vendor") != "0x8086" or not (read(dev / "class") or "").startswith("0x03"):
            continue
        device_id = read(dev / "device")
        driver = dev / "driver"
        node = read(dev / "numa_node")
        devices.append({
            "pci_slot": dev.name,
            "device_id": device_id,
            "model": MODELS.get(device_id, "unmapped Intel display device"),
            "driver": driver.resolve().name if driver.is_symlink() else None,
            "render_nodes": sorted(p.name for p in (dev / "drm").glob("renderD*")),
            "numa_node": None if node in (None, "-1") else int(node),
            "current_link_speed": read(dev / "current_link_speed"),
            "current_link_width": read(dev / "current_link_width"),
            "max_link_speed": read(dev / "max_link_speed"),
            "max_link_width": read(dev / "max_link_width"),
        })
    return devices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sysfs", type=Path, default=Path("/sys/bus/pci/devices"))
    args = parser.parse_args()
    try:
        devices = inventory(args.sysfs)
    except OSError as exc:
        parser.exit(1, f"cannot enumerate PCI devices: {exc}\n")
    print(json.dumps({"source": "Linux PCI sysfs", "devices": devices}, indent=2))


if __name__ == "__main__":
    main()
