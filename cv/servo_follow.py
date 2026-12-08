"""Turn the robot head (camera + G-19 speaker) toward a recognised object.

object_id.py  --UDP 5055-->  servo_follow.py  --COM9 "1509\\n"-->  ArduinoServoDial.ino (D6)

The camera rides on the head, so this is closed-loop: keep the object in the image centre.
The Arduino sketch ramps 3 us every 20 ms (= 150 us/s), so we predict where the servo
actually is and only correct from there; otherwise the 0.3 s vision lag causes overshoot.

    .venv\\Scripts\\python.exe servo_follow.py                 # follow the tumbler on COM9
    .venv\\Scripts\\python.exe servo_follow.py --dry-run       # no Arduino: just print
    .venv\\Scripts\\python.exe servo_follow.py --invert        # if the head turns the wrong way
"""
import argparse
import json
import socket
import time

RAMP_US_PER_S = 3 / 0.020  # must match ArduinoServoDial.ino (3 us per 20 ms)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--target", default="tumbler")
    p.add_argument("--port", default="COM9")
    p.add_argument("--home", type=int, default=1509, help="pulse that faces straight ahead")
    p.add_argument("--min", type=int, default=1100, help="safe limit (sketch allows 900)")
    p.add_argument("--max", type=int, default=1900, help="safe limit (sketch allows 2100)")
    p.add_argument("--us-per-frame", type=float, default=600,
                   help="pulse change that moves the view by one full image width (~camera FOV)")
    p.add_argument("--gain", type=float, default=0.6, help="fraction of the error corrected per step")
    p.add_argument("--deadband", type=float, default=0.06, help="ignore errors under this (fraction of width)")
    p.add_argument("--lost-home", type=float, default=0, help="return home after N s without the object (0=stay)")
    p.add_argument("--invert", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    link = None
    if not a.dry_run:
        import serial
        link = serial.Serial(a.port, 115200, timeout=0)
        time.sleep(2.0)  # Uno resets when the port opens

    def send(us):
        us = int(max(a.min, min(a.max, us)))
        if link:
            link.write(f"{us}\n".encode())
        return us

    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    udp.bind(("127.0.0.1", 5055))
    udp.settimeout(0.2)

    target = send(a.home)          # commanded pulse
    actual = float(a.home)         # predicted servo position (follows the Arduino ramp)
    last_t = time.monotonic()
    last_seen = last_t
    print(f"following '{a.target}'  home={a.home}  limits={a.min}-{a.max}  {'DRY RUN' if a.dry_run else a.port}")

    while True:
        try:
            msg = json.loads(udp.recv(65536))
        except socket.timeout:
            msg = None
        now = time.monotonic()
        step = RAMP_US_PER_S * (now - last_t)
        actual += max(-step, min(step, target - actual))
        last_t = now
        if not msg:
            continue
        obj = next((o for o in msg["objects"] if o["name"] == a.target), None)
        if obj is None:
            if a.lost_home and now - last_seen > a.lost_home and target != a.home:
                target = send(a.home)
                print("lost -> home")
            continue
        last_seen = now
        if abs(actual - target) > 20:
            continue  # still turning: the image does not show the final view yet
        x1, _, x2, _ = obj["box"]
        err = ((x1 + x2) / 2) / msg["w"] - 0.5          # -0.5 (left) .. +0.5 (right)
        if abs(err) < a.deadband:
            continue
        direction = -1 if a.invert else 1
        new = send(actual + direction * a.gain * err * a.us_per_frame)
        if new != target:
            target = new
            print(f"{a.target} err {err:+.2f} -> {target} us  (score {obj['score']:.2f})")


if __name__ == "__main__":
    main()
