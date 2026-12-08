"""Pi USB camera -> laptop, as MJPEG over SSH (same pipe as the Codex preview)."""
from pathlib import Path
import subprocess

import cv2
import numpy as np

PI = "git@192.168.0.115"
KEY = Path.home() / ".ssh" / "git_pi_codex_ed25519"
CAMERA = "/dev/v4l/by-id/usb-Suyin_HD_Camera_200910120001-video-index0"


def open_pi(fps=8):
    command = (f"ffmpeg -nostdin -loglevel error -f v4l2 -video_size 640x480 -i {CAMERA} "
               f"-vf fps={fps} -c:v mjpeg -f image2pipe pipe:1")
    return subprocess.Popen(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "-i", str(KEY), PI, command],
        stdout=subprocess.PIPE, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def frames(stream):
    pending = b""
    while chunk := stream.read1(65536):
        pending += chunk
        while (start := pending.find(b"\xff\xd8")) >= 0:
            end = pending.find(b"\xff\xd9", start + 2)
            if end < 0:
                pending = pending[start:]
                break
            jpeg, pending = pending[start:end + 2], pending[end + 2:]
            frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            if frame is not None:
                yield frame
        if start < 0:
            pending = pending[-1:]


def webcam_frames(index=0):
    cap = cv2.VideoCapture(index)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        yield frame
