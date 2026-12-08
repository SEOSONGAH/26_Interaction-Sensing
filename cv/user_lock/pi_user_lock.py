"""Palm-selected User that stays locked to *that person's face* (no names).

손바닥으로 고른 사람의 얼굴 임베딩(SFace)을 세션 동안 기억해서,
- 옆에 다른 사람이 들어와도 User 유지
- User가 나가고 다른 사람이 같은 자리에 앉아도 User가 넘어가지 않음 (Lost 상태로 보류)
- 같은 사람이 돌아오면 얼굴이 맞을 때만 자동 복귀

Run (same interpreter as pi_person_preview.py):
    python outputs/pi_user_lock.py

Needs in work/models/:
    face_detection_yunet_2023mar.onnx
    face_recognition_sface_2021dec.onnx
"""
from pathlib import Path
import subprocess
from time import monotonic

import pi_person_preview as base  # reuses frames(), PalmSelection recognizer, tumbler code

cv2, np = base.cv2, base.np
MODELS = base.WORK / "models"

# SFace cosine similarity: OpenCV reference threshold for "same person" is 0.363.
SAME_PERSON = 0.42      # stricter than reference: we prefer "Lost" over handing User to someone else
KEEP_TRACKING = 0.32    # lower bar only when the face is also where the User just was
AMBIGUOUS_MARGIN = 0.08  # two faces this close in score -> pause instead of guessing


class FaceID:
    def __init__(self):
        self.detector = cv2.FaceDetectorYN.create(
            str(MODELS / "face_detection_yunet_2023mar.onnx"), "", (640, 480), 0.8, 0.3, 20)
        self.recognizer = cv2.FaceRecognizerSF.create(
            str(MODELS / "face_recognition_sface_2021dec.onnx"), "")

    def detect(self, frame):
        h, w = frame.shape[:2]
        self.detector.setInputSize((w, h))
        _, rows = self.detector.detect(frame)
        if rows is None:
            return []
        faces = []
        for row in rows:
            x, y, bw, bh = (int(v) for v in row[:4])
            if bw < 40 or bh < 40:  # too small to compare reliably
                continue
            feature = self.recognizer.feature(self.recognizer.alignCrop(frame, row)).ravel()
            faces.append({"box": (x, y, bw, bh), "feat": feature / np.linalg.norm(feature)})
        return faces


def near(a, b, factor=0.8):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return (abs(ax + aw / 2 - bx - bw / 2) <= max(aw, bw) * factor
            and abs(ay + ah / 2 - by - bh / 2) <= max(ah, bh) * factor)


class UserLock:
    """States: none (아무도 선택 안 됨) / locked (User 추적 중) / lost (User 안 보임, 보류)."""
    MAX_GALLERY = 30

    def __init__(self):
        self.palm = base.PalmSelection()   # only its hold-to-select logic + mediapipe model
        self.reset()

    def reset(self):
        self.palm.reset_user()
        self.gallery = []       # unit embeddings of the selected person
        self.pending = []       # embeddings gathered while the palm is held
        self.state = "none"
        self.last_box = None
        self.last_added = 0.0

    def similarity(self, feat):
        if not self.gallery:
            return 0.0
        return float(np.max(np.stack(self.gallery) @ feat))

    def remember(self, feat, now):
        # Keep adding views (pose/light changes) but only from confident matches.
        if now - self.last_added > 0.7:
            self.gallery.append(feat)
            self.gallery = self.gallery[-self.MAX_GALLERY:]
            self.last_added = now

    # ---------- selection by open palm ----------
    def palm_target(self, frame, faces, now):
        boxes = [f["box"] for f in faces]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.palm.recognizer.recognize_for_video(
            self.palm.mp.Image(image_format=self.palm.mp.ImageFormat.SRGB, data=rgb), int(now * 1000))
        height, width = frame.shape[:2]
        palms = []
        for i, landmarks in enumerate(result.hand_landmarks):
            for p in landmarks:
                cv2.circle(frame, (int(p.x * width), int(p.y * height)), 3, (50, 50, 245), -1)
            g = result.gestures[i] if i < len(result.gestures) else []
            if (g and g[0].category_name == "Open_Palm" and g[0].score >= 0.5) or base.fingers_extended(landmarks):
                palms.append(landmarks[9])
        if len(palms) != 1:
            return None
        px, py = palms[0].x * width, palms[0].y * height
        nearby = [b for b in boxes if abs(px - (b[0] + b[2] / 2)) <= 1.8 * b[2] and b[1] - b[3] <= py <= b[1] + 2 * b[3]]
        if len(nearby) != 1:
            return None
        cv2.circle(frame, (int(px), int(py)), 8, (0, 210, 255), 2)
        return nearby[0]

    def update(self, frame, faces):
        """Returns (labels per face, status). labels: list of (face, role, score, progress)."""
        now = monotonic()
        labels = [[f, "Other", self.similarity(f["feat"]), 0.0] for f in faces]

        # 1) Already have a person: find them by face, never by seat.
        if self.gallery:
            ranked = sorted(labels, key=lambda l: l[2], reverse=True)
            best = ranked[0] if ranked else None
            second = ranked[1][2] if len(ranked) > 1 else -1.0
            if best is not None:
                close_to_last = self.last_box is not None and near(best[0]["box"], self.last_box)
                strong = best[2] >= SAME_PERSON
                continuing = self.state == "locked" and close_to_last and best[2] >= KEEP_TRACKING
                if (strong or continuing) and best[2] - second < AMBIGUOUS_MARGIN and second >= KEEP_TRACKING:
                    self.state = "lost"
                    return labels, "Two faces look similar - User paused (raise palm to reselect)"
                if strong or continuing:
                    best[1] = "User"
                    self.state = "locked"
                    self.last_box = best[0]["box"]
                    if best[2] >= 0.5:
                        self.remember(best[0]["feat"], now)
                    return labels, f"User locked  (match {best[2]:.2f})"
            self.state = "lost"
            self.last_box = None

        # 2) No person (or lost): an open palm (re)selects. Lost user also auto-returns via step 1.
        target = self.palm_target(frame, faces, now)
        box, progress, status = self.palm.advance(now, target)
        if target is not None:
            for l in labels:
                if l[0]["box"] == target:
                    l[1], l[3] = "Selecting", progress
                    self.pending.append(l[0]["feat"])
        if progress >= 1.0 and self.pending:
            self.gallery = self.pending[-10:]
            self.pending = []
            self.palm.selected = None  # PalmSelection's position tracking is not used here
            self.state = "locked"
            self.last_box = box
            return labels, "User selected"
        if target is None and progress == 0.0:
            self.pending = []
        if self.state == "lost":
            return labels, "User not in view - waiting for the same face (or palm to reselect)"
        return labels, status


COLORS = {"User": (70, 230, 100), "Other": (150, 150, 150), "Selecting": (0, 210, 255)}


def draw(frame, labels):
    for face, role, score, progress in labels:
        x, y, w, h = face["box"]
        color = COLORS[role]
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        text = f"{role} {score:.2f}" if score else role
        cv2.putText(frame, text, (x, max(20, y - 7)), cv2.FONT_HERSHEY_SIMPLEX, .6, (20, 20, 20), 4, cv2.LINE_AA)
        cv2.putText(frame, text, (x, max(20, y - 7)), cv2.FONT_HERSHEY_SIMPLEX, .6, color, 2, cv2.LINE_AA)
        if role == "Selecting":
            bar_y = min(y + h + 8, frame.shape[0] - 12)
            cv2.rectangle(frame, (x, bar_y), (x + w, bar_y + 8), (45, 45, 45), -1)
            cv2.rectangle(frame, (x, bar_y), (x + int(w * progress), bar_y + 8), color, -1)


def live_preview():
    import queue
    import threading
    import tkinter as tk

    camera = "/dev/v4l/by-id/usb-Suyin_HD_Camera_200910120001-video-index0"
    command = (f"ffmpeg -nostdin -loglevel error -f v4l2 -video_size 640x480 -i {camera} "
               "-vf fps=8 -c:v mjpeg -f image2pipe pipe:1")
    faceid = FaceID()
    lock = UserLock()
    key = Path.home() / ".ssh" / "git_pi_codex_ed25519"
    capture = subprocess.Popen(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "-i", str(key), "git@192.168.0.115", command],
        stdout=subprocess.PIPE, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    latest = queue.Queue(maxsize=1)
    commands = queue.SimpleQueue()

    def receive():
        for frame in base.frames(capture.stdout):
            while not commands.empty():
                if commands.get_nowait() == "reset":
                    lock.reset()
            labels, status = lock.update(frame, faceid.detect(frame))
            draw(frame, labels)
            _, ppm = cv2.imencode(".ppm", frame)
            try:
                latest.get_nowait()
            except queue.Empty:
                pass
            latest.put_nowait((ppm.tobytes(), f"[{lock.state}] {status}   |   gallery {len(lock.gallery)}"))

    root = tk.Tk()
    root.title("Getting in Touch - User Lock (face memory)")
    canvas = tk.Canvas(root, width=640, height=480, highlightthickness=0)
    canvas.pack()
    preview = canvas.create_image(0, 0, anchor="nw")
    status = tk.Label(root, text="Connecting to Pi camera...")
    status.pack()
    tk.Button(root, text="Reset user", command=lambda: commands.put("reset")).pack()
    worker = threading.Thread(target=receive, daemon=True)
    worker.start()

    def refresh():
        try:
            data, message = latest.get_nowait()
            canvas.photo = tk.PhotoImage(data=data, format="PPM")
            canvas.itemconfigure(preview, image=canvas.photo)
            status.configure(text=message)
        except queue.Empty:
            if not worker.is_alive():
                status.configure(text="Camera stream ended. Is another preview using the Pi camera?")
                return
        root.after(50, refresh)

    refresh()
    try:
        root.mainloop()
    finally:
        capture.terminate()
        worker.join(timeout=2)
        lock.palm.recognizer.close()


if __name__ == "__main__":
    live_preview()
