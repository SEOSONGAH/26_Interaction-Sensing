"""Servo Dial for the robot head (like the Arduino ServoDial GUI, but over SSH).

Slider / buttons -> SSH stdin -> pi_servo_daemon.py on the Pi -> USB -> Arduino Nano (NanoServoDial.ino, D6).
Optional: "Follow tumbler" uses object_id.py's UDP stream (port 5055).

    .venv\\Scripts\\python.exe servo_dial.py
"""
import json
import socket
import subprocess
import threading
import time
import tkinter as tk
from pathlib import Path

HERE = Path(__file__).resolve().parent
PI = "git@192.168.0.115"
KEY = Path.home() / ".ssh" / "git_pi_codex_ed25519"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "-i", str(KEY), PI]
SETTINGS = HERE / "servo_settings.json"


def load_settings():
    try:
        return json.loads(SETTINGS.read_text())
    except (OSError, ValueError):
        return {"home": 1509, "speed": 10, "invert": False}


def main():
    settings = load_settings()
    # copy the daemon to the Pi and start it; its stdin is our command channel
    subprocess.run(["scp", "-q", "-i", str(KEY), str(HERE / "pi_servo_daemon.py"), f"{PI}:pi_servo_daemon.py"],
                   check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    # an old daemon would keep the GPIO busy
    subprocess.run(SSH + ["pkill -f '[p]ython3 -u pi_servo_daemon.py'; sleep 0.5"],
                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    pi = subprocess.Popen(SSH + ["python3", "-u", "pi_servo_daemon.py"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))

    root = tk.Tk()
    root.title("Getting in Touch - Pi Servo Dial")
    status = tk.StringVar(value="connected to Pi")
    value = tk.IntVar(value=settings["home"])
    follow = tk.BooleanVar(value=False)
    invert = tk.BooleanVar(value=settings.get("invert", False))
    speed = tk.IntVar(value=settings.get("speed", 10))

    def send(text):
        try:
            pi.stdin.write(text + "\n")
            pi.stdin.flush()
        except (OSError, ValueError):
            status.set("Pi connection lost - restart the dial")

    def save():
        SETTINGS.write_text(json.dumps(settings))

    last_sent = {"v": None}

    def on_slide(_=None):
        v = value.get()
        if v != last_sent["v"]:
            last_sent["v"] = v
            send(str(v))
            label.configure(text=f"{v} us   ({v - settings['home']:+d} from home)")

    def nudge(d):
        value.set(max(900, min(2100, value.get() + d)))
        on_slide()

    def set_home():
        settings["home"] = value.get()
        save()
        status.set(f"home saved: {settings['home']} us")
        on_slide()

    def go_home():
        value.set(settings["home"])
        on_slide()

    def set_speed(_=None):
        settings["speed"] = speed.get()
        save()
        send(f"S{settings['speed']}")

    tk.Label(root, text="Pulse width (us)").pack()
    tk.Scale(root, from_=900, to=2100, orient="horizontal", length=520, resolution=1,
             variable=value, command=on_slide, showvalue=False).pack(padx=10)
    label = tk.Label(root, text="", font=("Segoe UI", 14))
    label.pack()
    row = tk.Frame(root)
    row.pack(pady=4)
    for d in (-50, -10, -1, +1, +10, +50):
        tk.Button(row, text=f"{d:+d}", width=5, command=lambda d=d: nudge(d)).pack(side="left")
    row2 = tk.Frame(root)
    row2.pack(pady=4)
    tk.Button(row2, text="Home", width=10, command=go_home).pack(side="left", padx=3)
    tk.Button(row2, text="Set current as Home", command=set_home).pack(side="left", padx=3)
    tk.Button(row2, text="Release (OFF)", command=lambda: (send("OFF"), status.set("pulses off"))).pack(side="left", padx=3)
    row3 = tk.Frame(root)
    row3.pack(pady=4)
    tk.Label(row3, text="Speed").pack(side="left")
    tk.Scale(row3, from_=1, to=40, orient="horizontal", length=160, variable=speed,
             command=set_speed).pack(side="left")
    tk.Checkbutton(row3, text="Follow tumbler", variable=follow).pack(side="left", padx=12)
    tk.Checkbutton(row3, text="invert", variable=invert,
                   command=lambda: (settings.update(invert=invert.get()), save())).pack(side="left")
    tk.Label(root, textvariable=status, fg="#555").pack(pady=(4, 8))

    set_speed()
    go_home()

    def pi_log():
        for line in pi.stdout:
            if not line.startswith("POS"):
                status.set("Pi: " + line.strip())
        status.set("Pi connection closed")

    threading.Thread(target=pi_log, daemon=True).start()

    # --- follow mode: keep the tumbler in the image centre (camera on the head) ---
    def follower():
        udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            udp.bind(("127.0.0.1", 5055))
        except OSError:
            return  # another follower (servo_follow.py) is running
        udp.settimeout(0.3)
        settle_until = 0.0
        while True:
            try:
                msg = json.loads(udp.recv(65536))
            except socket.timeout:
                continue
            if not follow.get() or time.monotonic() < settle_until:
                continue
            obj = next((o for o in msg["objects"] if o["name"] == "tumbler"), None)
            if not obj:
                continue
            err = (obj["box"][0] + obj["box"][2]) / 2 / msg["w"] - 0.5
            if abs(err) < 0.06:
                continue
            step = int(0.6 * err * 600) * (-1 if invert.get() else 1)
            new = max(1100, min(1900, value.get() + step))
            settle_until = time.monotonic() + abs(step) / (speed.get() * 50) + 0.5  # ramp time + vision lag
            root.after(0, lambda v=new: (value.set(v), on_slide()))

    threading.Thread(target=follower, daemon=True).start()

    def close():
        send("OFF")
        time.sleep(0.2)
        pi.terminate()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", close)
    root.mainloop()


if __name__ == "__main__":
    main()
