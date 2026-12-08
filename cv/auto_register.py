"""Hands-free registration: for each name, wait until an object is held up close
(big candidate box), trigger a 5 s recording, then wait until it is put away.

    python auto_register.py tumbler water_bottle
"""
import json
import socket
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ctl = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)


def held_object():
    try:
        dets = json.loads((HERE / "live.json").read_text())["dets"]
    except (OSError, ValueError, KeyError):
        return False
    return any((d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]) > 0.05 * 640 * 480
               and d["prompt"] not in ("picture frame", "photo frame") for d in dets)


for name in sys.argv[1:]:
    print(f"[{name}] waiting: hold it up close to the camera", flush=True)
    seen = 0
    while seen < 2:  # ~2 s of a held object
        seen = seen + 1 if held_object() else 0
        time.sleep(1)
    ctl.sendto(f"record {name}".encode(), ("127.0.0.1", 5056))
    print(f"[{name}] recording 5 s - rotate slowly", flush=True)
    time.sleep(6.5)
    print(f"[{name}] done - put it down / away", flush=True)
    gone = 0
    while gone < 3:
        gone = gone + 1 if not held_object() else 0
        time.sleep(1)
print("all registered", flush=True)
