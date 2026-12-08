"""Preview person and face locations from the Pi USB camera."""
import argparse
from pathlib import Path
import subprocess
import sys
from time import monotonic

WORK = Path(__file__).resolve().parents[1] / "work"
sys.path[:0] = [str(WORK / "eye-deps"), str(WORK / "palm-deps")]
import cv2
import numpy as np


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


def select_face(candidates, frame_shape):
    height, width = frame_shape[:2]
    seated_faces = [
        (x, y, w, h) for x, y, w, h in candidates
        if 0.30 * width <= x + w / 2 <= 0.70 * width
        and 0.25 * height <= y + h / 2 <= 0.85 * height
    ]
    return max(seated_faces, key=lambda box: box[2] * box[3], default=None)


class FaceConfirmation:
    def __init__(self):
        self.previous = None
        self.count = 0

    def update(self, candidate):
        if candidate is None:
            self.previous = None
            self.count = 0
            return None
        x, y, w, h = candidate
        stable = False
        if self.previous is not None:
            px, py, pw, ph = self.previous
            stable = (abs(x + w / 2 - px - pw / 2) <= pw / 2
                      and abs(y + h / 2 - py - ph / 2) <= ph / 2)
        self.previous = candidate
        self.count = self.count + 1 if stable else 1
        return candidate if self.count >= 3 else None


def annotate(frame, confirmation=None, gesture=None):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    candidates = frontal_face.detectMultiScale(cv2.equalizeHist(gray), 1.1, 5, minSize=(60, 60))
    if gesture is not None:
        return gesture.annotate(frame, candidates)
    candidate = select_face(candidates, frame.shape)
    if confirmation is not None:
        candidate = confirmation.update(candidate)
    if candidate is None:
        return "No confirmed face"
    x, y, w, h = candidate
    cx, cy = x + w // 2, y + h // 2
    color = (255, 210, 40)
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    cv2.circle(frame, (cx, cy), 3, color, -1)
    cv2.putText(frame, f"Face ({cx}, {cy})", (x, max(18, y - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2)
    return "Seated face detected"


def nearby_face(first, second):
    return all(
        abs(first[axis] + first[axis + 2] / 2 - second[axis] - second[axis + 2] / 2)
        <= max(first[axis + 2], second[axis + 2]) * 0.65
        for axis in (0, 1)
    )


def fingers_extended(landmarks):
    wrist = np.array((landmarks[0].x, landmarks[0].y, landmarks[0].z))
    extended = 0
    for base in (5, 9, 13, 17):
        points = np.array([(p.x, p.y, p.z) for p in landmarks[base:base + 4]])
        outward = points[1] - points[0]
        fingertip = points[3] - points[1]
        reach = np.linalg.norm(fingertip)
        if (np.dot(outward, fingertip) > 0.60 * np.linalg.norm(outward) * reach
                and np.linalg.norm(points[3] - wrist) > 1.20 * np.linalg.norm(points[1] - wrist)):
            extended += 1
    return extended == 4


class PalmSelection:
    HOLD_SECONDS = 3.0
    DROPOUT_GRACE = 1.0

    def __init__(self):
        import mediapipe as mp

        self.mp = mp
        options = mp.tasks.vision.GestureRecognizerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_buffer=(WORK / "gesture_recognizer.task").read_bytes()
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=2,
        )
        self.recognizer = mp.tasks.vision.GestureRecognizer.create_from_options(options)
        self.candidate = None
        self.held_seconds = 0.0
        self.last_palm = None
        self.selected = None
        self.previous_gray = None
        self.track_points = None
        self.tracking_lost = False

    def reset_user(self):
        self.selected = self.candidate = self.previous_gray = self.track_points = None
        self.tracking_lost = False
        self.held_seconds = 0.0

    def seed_track(self, gray, face):
        x, y, w, h = face
        # Use facial features inside the box, away from the background and hood.
        left, top = x + w // 5, y + h // 4
        crop = gray[top:y + 4*h//5, left:x + 4*w//5]
        points = cv2.goodFeaturesToTrack(crop, 60, 0.02, 4)
        self.previous_gray = gray
        if points is not None and len(points) >= 8:
            self.track_points = points + np.array([left, top], dtype=np.float32)
        else:
            self.tracking_lost = True

    def follow_user(self, gray, faces):
        if not self.tracking_lost:
            points, valid, errors = cv2.calcOpticalFlowPyrLK(
                self.previous_gray, gray, self.track_points, None)
            if points is not None:
                good = (valid.ravel() == 1) & (errors.ravel() < 16)
                if good.sum() >= max(8, len(good) * 0.65):
                    previous = self.track_points[good, 0]
                    current = points[good, 0]
                    motion = current - previous
                    dx, dy = np.median(motion, axis=0)
                    x, y, w, h = self.selected
                    predicted = (round(x + dx), round(y + dy), w, h)
                    coherent = np.linalg.norm(motion - (dx, dy), axis=1) < max(5, w * 0.06)
                    matches = [face for face in faces if nearby_face(face, predicted)]
                    if (coherent.mean() >= 0.7 and len(matches) == 1
                            and abs(dx) < w * 0.35 and abs(dy) < h * 0.35):
                        self.selected = matches[0]
                        self.previous_gray = gray
                        self.track_points = points[good][coherent]
                        return self.selected, 1.0, "User selected"
            self.tracking_lost = True
        return None, 0.0, "User tracking paused - raise an open palm to select again"

    def advance(self, now, target):
        if target is None:
            if self.candidate is not None and now - self.last_palm <= self.DROPOUT_GRACE:
                return self.candidate, self.held_seconds / self.HOLD_SECONDS, "Palm briefly lost - keep holding"
            self.candidate = None
            self.held_seconds = 0.0
            return None, 0.0, "Show an open palm beside your face"
        if (self.candidate is None or not nearby_face(target, self.candidate)
                or now - self.last_palm > self.DROPOUT_GRACE):
            self.held_seconds = 0.0
        else:
            self.held_seconds += now - self.last_palm
        self.candidate = target
        self.last_palm = now
        progress = min(self.held_seconds / self.HOLD_SECONDS, 1.0)
        if progress >= 1.0:
            self.selected = target
            self.candidate = None
            return target, progress, "User selected"
        return target, progress, f"Hold open palm  {self.held_seconds:.1f} / 3.0 s"

    def annotate(self, frame, faces):
        now = monotonic()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        target = None
        eligible = list(faces)
        if self.candidate is not None:
            eligible = [face for face in eligible if nearby_face(face, self.candidate)]
        if self.selected is None or self.tracking_lost:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = self.recognizer.recognize_for_video(
                self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb),
                int(now * 1000),
            )
            palms = []
            height, width = frame.shape[:2]
            for index, landmarks in enumerate(result.hand_landmarks):
                for point in landmarks:
                    cv2.circle(frame, (int(point.x * width), int(point.y * height)),
                               3, (50, 50, 245), -1)
                gestures = result.gestures[index] if index < len(result.gestures) else []
                open_palm = (gestures and gestures[0].category_name == "Open_Palm"
                             and gestures[0].score >= 0.5)
                if open_palm or fingers_extended(landmarks):
                    palms.append(landmarks[9])
            if len(palms) == 1:
                palm_x, palm_y = palms[0].x * width, palms[0].y * height
                nearby = [(x, y, w, h) for x, y, w, h in eligible
                          if abs(palm_x - (x + w / 2)) <= 1.8 * w
                          and y - h <= palm_y <= y + 2 * h]
                if len(nearby) == 1:
                    target = nearby[0]
                    cv2.circle(frame, (int(palm_x), int(palm_y)), 8, (0, 210, 255), 2)
            face, progress, status = self.advance(now, target)
            if progress >= 1.0 and face is not None:
                self.tracking_lost = False
                self.seed_track(gray, face)
            elif self.tracking_lost and face is None:
                status = "User tracking paused - raise an open palm to select again"
        else:
            face, progress, status = self.follow_user(gray, faces)
        if face is not None:
            x, y, w, h = face
            active = self.selected is not None and not self.tracking_lost
            color = (70, 230, 100) if active else (0, 210, 255)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            if active:
                label_position = (x, max(20, y - 7))
                cv2.putText(frame, "User", label_position, cv2.FONT_HERSHEY_SIMPLEX,
                            0.65, (20, 20, 20), 4, cv2.LINE_AA)
                cv2.putText(frame, "User", label_position, cv2.FONT_HERSHEY_SIMPLEX,
                            0.65, color, 2, cv2.LINE_AA)
            bar_y = min(y + h + 8, frame.shape[0] - 12)
            cv2.rectangle(frame, (x, bar_y), (x + w, bar_y + 8), (45, 45, 45), -1)
            cv2.rectangle(frame, (x, bar_y), (x + int(w * progress), bar_y + 8), color, -1)
        return status


class TumblerDetector:
    LABELS = {39: "bottle", 41: "cup"}
    SIZE = 640

    def __init__(self):
        self.network = cv2.dnn.readNetFromONNX(str(WORK / "yolov5n.onnx"))

    def detect(self, frame):
        height, width = frame.shape[:2]
        scale = self.SIZE / max(width, height)
        resized = cv2.resize(frame, (round(width * scale), round(height * scale)))
        canvas = np.full((self.SIZE, self.SIZE, 3), 114, np.uint8)
        canvas[:resized.shape[0], :resized.shape[1]] = resized
        self.network.setInput(cv2.dnn.blobFromImage(canvas, 1 / 255, swapRB=True))
        rows = self.network.forward()[0]
        candidates = rows[rows[:, 4] >= 0.25]
        classes = candidates[:, 5:].argmax(axis=1)
        boxes, scores, labels = [], [], []
        for row, class_id in zip(candidates, classes):
            score = float(row[4] * row[5 + class_id])
            if class_id not in self.LABELS or score < 0.25:
                continue
            x, y, w, h = row[:4] / scale
            left, top = max(0, round(x - w / 2)), max(0, round(y - h / 2))
            right, bottom = min(width, round(x + w / 2)), min(height, round(y + h / 2))
            if right > left and bottom > top:
                boxes.append((left, top, right - left, bottom - top))
                scores.append(score)
                labels.append(self.LABELS[class_id])
        keep = cv2.dnn.NMSBoxes(boxes, scores, 0.24, 0.45)
        return [(boxes[index], labels[index], scores[index]) for index in keep]

    def draw(self, frame, detections):
        for (x, y, w, h), label, score in detections:
            color = (245, 125, 220)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, f"Tumbler? {label} {score:.0%}", (x, max(18, y - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, .5, (18, 18, 18), 4, cv2.LINE_AA)
            cv2.putText(frame, f"Tumbler? {label} {score:.0%}", (x, max(18, y - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1, cv2.LINE_AA)


class RegisteredTumbler:
    def __init__(self, frame, bounds):
        x, y, w, h = bounds
        crop = cv2.cvtColor(frame[y:y+h, x:x+w], cv2.COLOR_BGR2GRAY)
        self.templates = [cv2.resize(crop, None, fx=scale, fy=scale)
                          for scale in (0.75, 0.9, 1.0, 1.15, 1.3)]

    def detect(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        best = None
        best_score = 0.63
        for template in self.templates:
            h, w = template.shape
            if h > gray.shape[0] or w > gray.shape[1]:
                continue
            response = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
            _, score, _, (x, y) = cv2.minMaxLoc(response)
            if score > best_score:
                best, best_score = (x, y, w, h), score
        return best


def live_preview():
    import queue
    import threading
    import tkinter as tk

    camera = "/dev/v4l/by-id/usb-Suyin_HD_Camera_200910120001-video-index0"
    command = f"ffmpeg -nostdin -loglevel error -f v4l2 -video_size 640x480 -i {camera} -vf fps=8 -c:v mjpeg -f image2pipe pipe:1"
    gesture = PalmSelection()
    tumbler = TumblerDetector()
    key = Path.home() / ".ssh" / "git_pi_codex_ed25519"
    capture = subprocess.Popen(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "-i", str(key),
         "git@192.168.0.115", command],
        stdout=subprocess.PIPE, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    latest = queue.Queue(maxsize=1)
    commands = queue.SimpleQueue()

    def receive():
        detections = []
        next_detection = 0.0
        reference = None
        for frame in frames(capture.stdout):
            raw = frame.copy()
            while not commands.empty():
                action, value = commands.get_nowait()
                if action == "tumbler":
                    reference = RegisteredTumbler(*value)
                    next_detection = 0.0
                elif action == "reset":
                    gesture.reset_user()
            now = monotonic()
            if now >= next_detection:
                detections = reference.detect(raw) if reference else tumbler.detect(raw)
                next_detection = now + 0.25
            status = annotate(frame, gesture=gesture)
            if reference:
                if detections is not None:
                    x, y, w, h = detections
                    color = (245, 125, 220)
                    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                    cv2.putText(frame, "Tumbler", (x, max(18, y-6)),
                                cv2.FONT_HERSHEY_SIMPLEX, .6, color, 2, cv2.LINE_AA)
                status += "   |   Tumbler found" if detections else "   |   Registered tumbler out of view"
            else:
                tumbler.draw(frame, detections)
                status += f"   |   Tumbler candidates: {len(detections)}"
            _, ppm = cv2.imencode(".ppm", frame)
            try:
                latest.get_nowait()
            except queue.Empty:
                pass
            latest.put_nowait((ppm.tobytes(), status, raw))

    root = tk.Tk()
    root.title("Getting in Touch - Palm User Selection")
    image = tk.Canvas(root, width=640, height=480, highlightthickness=0)
    image.pack()
    preview = image.create_image(0, 0, anchor="nw")
    selection = image.create_rectangle(0, 0, 0, 0, outline="#ee8ef0", width=2, state="hidden")
    status = tk.Label(root, text="Connecting to Pi camera...")
    status.pack()
    controls = tk.Frame(root)
    controls.pack()
    frozen = None
    current = None
    anchor = None

    def register():
        nonlocal frozen
        if current is not None:
            frozen = current
            status.configure(text="Drag a box around the tumbler body")

    def start_box(event):
        nonlocal anchor
        if frozen is not None:
            anchor = (event.x, event.y)
            image.coords(selection, *anchor, *anchor)
            image.itemconfigure(selection, state="normal")

    def drag_box(event):
        if anchor is not None:
            image.coords(selection, *anchor, event.x, event.y)

    def finish_box(event):
        nonlocal anchor, frozen
        if anchor is None:
            return
        height, width = frozen.shape[:2]
        x1, x2 = sorted((anchor[0], max(0, min(event.x, width))))
        y1, y2 = sorted((anchor[1], max(0, min(event.y, height))))
        anchor = None
        image.itemconfigure(selection, state="hidden")
        if x2 - x1 < 25 or y2 - y1 < 25:
            status.configure(text="Drag a larger box around the tumbler body")
            return
        commands.put(("tumbler", (frozen, (x1, y1, x2-x1, y2-y1))))
        frozen = None

    def cancel_registration(_event):
        nonlocal frozen, anchor
        frozen = anchor = None
        image.itemconfigure(selection, state="hidden")

    image.bind("<Button-1>", start_box)
    image.bind("<B1-Motion>", drag_box)
    image.bind("<ButtonRelease-1>", finish_box)
    root.bind("<Escape>", cancel_registration)
    tk.Button(controls, text="Register tumbler", command=register).pack(side="left")
    tk.Button(controls, text="Reset user", command=lambda: commands.put(("reset", None))).pack(side="left")
    root.minsize(360, 100)
    worker = threading.Thread(target=receive, daemon=True)
    worker.start()

    def update():
        nonlocal current
        try:
            data, message, raw = latest.get_nowait()
            if frozen is None:
                current = raw
                image.photo = tk.PhotoImage(data=data, format="PPM")
                image.itemconfigure(preview, image=image.photo)
                status.configure(text=message)
        except queue.Empty:
            if not worker.is_alive():
                status.configure(text="Camera stream ended. Check SSH and camera availability.")
                return
        root.after(50, update)

    update()
    try:
        root.mainloop()
    finally:
        capture.terminate()
        worker.join(timeout=2)
        if not worker.is_alive():
            gesture.recognizer.close()


frontal_face = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--frame", action="store_true", help="Read one JPEG from stdin")
    parser.add_argument("--output", default="pi-person-detection.jpg")
    args = parser.parse_args()
    if args.frame:
        frame = next(frames(sys.stdin.buffer), None)
        if frame is None:
            sys.exit("No camera frame received.")
        print(annotate(frame))
        if not cv2.imwrite(args.output, frame):
            sys.exit("Could not save the annotated frame.")
    else:
        live_preview()
