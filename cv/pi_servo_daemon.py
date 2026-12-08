"""Runs ON THE PI (started over SSH by servo_dial.py).
Forwards servo commands from stdin to the Arduino Nano on USB (NanoServoDial.ino):
    1509 | S10 | OFF | ?
The Nano does the pulse timing in hardware, so no jitter (Pi software PWM jittered).
"""
import glob
import sys
import threading
import time

import serial


def find_port():
    ports = sorted(glob.glob("/dev/serial/by-id/*")) + sorted(glob.glob("/dev/ttyUSB*")) + sorted(glob.glob("/dev/ttyACM*"))
    return ports[0] if ports else None


port = find_port()
if not port:
    print("ERR no Arduino Nano on USB (/dev/ttyUSB*, /dev/ttyACM*)", flush=True)
    sys.exit(1)
nano = serial.Serial(port, 115200, timeout=0.1)
time.sleep(2.0)  # Nano resets when the port opens
print(f"INFO Nano on {port}", flush=True)


def from_nano():
    while True:
        text = nano.readline().decode(errors="ignore").strip()
        if text:
            print(text, flush=True)


threading.Thread(target=from_nano, daemon=True).start()
for line in sys.stdin:
    cmd = line.strip()
    if cmd and not cmd.upper().startswith("PIN"):
        nano.write((cmd + "\n").encode())
nano.write(b"OFF\n")
