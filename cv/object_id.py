"""Recognise *our* objects (tumbler, plant, ...) and reject look-alikes (water bottle).

Stage 1  YOLO-World (open vocabulary) finds candidate objects.
Stage 2  DINOv2 embeds each crop; nearest registered gallery decides which object it is.
         Look-alikes (e.g. a water bottle) are registered as negatives, so they lose
         the vote instead of being mistaken for the tumbler.

Register: click a button, hold the object in front of the camera and slowly rotate it
for ~5 s. Crops are saved under cv/gallery/<name>/ and reloaded next time.

Run:  .venv\\Scripts\\python.exe object_id.py          (Pi camera)
      .venv\\Scripts\\python.exe object_id.py --webcam (laptop webcam)
"""
import argparse
import json
import queue
import socket
import threading
import time
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
GALLERY = HERE / "gallery"

# name -> (button text, is_persona_object). Negatives exist only to out-vote look-alikes.
OBJECTS = {
    "tumbler": ("Tumbler", True),
    "plant": ("Plant pot", True),
    "clock": ("Alarm clock", True),
    "calendar": ("Calendar", True),
    "frame": ("Photo frame", True),
    "water_bottle": ("Water bottle (NOT tumbler)", False),
}
# Which detector words count as "this kind of thing" when registering.
KINDS = {"tumbler": ("tumbler", "bottle", "cup", "mug"), "water_bottle": ("bottle", "tumbler", "cup"),
         "plant": ("plant", "pot"), "clock": ("clock",), "calendar": ("calendar",),
         "frame": ("frame",)}
PROMPTS = ["tumbler", "bottle", "cup", "mug", "potted plant", "flower pot", "alarm clock",
           "clock", "calendar", "picture frame", "photo frame"]

MATCH = 0.58     # min cosine similarity (tested: own tumbler 0.64-0.83, water bottle 0.33-0.52)
MARGIN = 0.04    # best object must beat the runner-up by this much
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Position gate (calibrated in servo_dial.py: "Save here"). An object is only accepted near the
# head angle where it was saved, and at roughly the saved size (= distance). Kills look-alikes elsewhere.
SETTINGS = HERE / "servo_settings.json"
US_PER_FRAME = 600   # servo pulse change that turns the view by one image width (same as follow mode)
POS_TOL = 150        # us: how far from the saved angle an object may appear
SIZE_TOL = 0.45      # box height may differ from the saved one by +-45%


class PositionGate:
    """Reads saved object positions + the live head pulse (UDP 5057 from servo_dial.py)."""
    def __init__(self):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", 5057))
        self.sock.setblocking(False)
        self.head = {"pulse": None, "moving": False, "t": 0.0}
        self.positions, self.sign, self.mtime = {}, 1, None

    def poll(self):
        try:
            while True:
                self.head = dict(json.loads(self.sock.recv(1024)), t=monotonic())
        except (BlockingIOError, ValueError):
            pass
        try:
            m = SETTINGS.stat().st_mtime
            if m != self.mtime:
                cfg = json.loads(SETTINGS.read_text())
                self.positions = cfg.get("positions", {})
                self.sign = -1 if cfg.get("invert") else 1
                self.mtime = m
        except (OSError, ValueError):
            pass

    def active(self):
        return self.head["pulse"] is not None and monotonic() - self.head["t"] < 2.0

    def check(self, name, box, width):
        """None if acceptable, otherwise a short reason."""
        saved = self.positions.get(name)
        if not saved or not self.active():
            return None
        if self.head["moving"]:
            return "moving"
        err = (box[0] + box[2]) / 2 / width - 0.5
        where = self.head["pulse"] + self.sign * err * US_PER_FRAME
        if abs(where - saved["pulse"]) > POS_TOL:
            return "wrong place"
        h = box[3] - box[1]
        if saved.get("h") and abs(h / saved["h"] - 1) > SIZE_TOL:
            return "wrong size"
        return None


class Detector:
    """Grounding DINO (open vocabulary). YOLO-World missed a hand-held tumbler entirely."""
    MODEL = "IDEA-Research/grounding-dino-tiny"

    def __init__(self):
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        self.processor = AutoProcessor.from_pretrained(self.MODEL)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(self.MODEL).to(DEVICE).eval()
        self.text = ". ".join(PROMPTS) + "."

    @torch.no_grad()
    def __call__(self, frame, conf=0.25):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        inputs = self.processor(images=rgb, text=self.text, return_tensors="pt",
                                size={"shortest_edge": 480, "longest_edge": 640}).to(DEVICE)
        with torch.autocast(DEVICE, dtype=torch.float16, enabled=DEVICE == "cuda"):
            out = self.model(**inputs)
        r = self.processor.post_process_grounded_object_detection(
            out, inputs.input_ids, threshold=conf, text_threshold=0.2, target_sizes=[frame.shape[:2]])[0]
        boxes = []
        labels = r.get("text_labels", r["labels"])
        for (x1, y1, x2, y2), c, label in zip(r["boxes"].tolist(), r["scores"].tolist(), labels):
            if (x2 - x1) * (y2 - y1) < 900 or (x2 - x1) * (y2 - y1) > 0.6 * frame.shape[0] * frame.shape[1]:
                continue
            boxes.append({"box": (int(x1), int(y1), int(x2), int(y2)), "conf": c, "prompt": label or "?"})
        # drop near-duplicate boxes (same object, several words)
        boxes.sort(key=lambda d: -d["conf"])
        kept = []
        for d in boxes:
            if all(Smoother.iou(d["box"], k["box"]) < 0.6 for k in kept):
                kept.append(d)
        return kept


class Embedder:
    def __init__(self):
        from transformers import AutoImageProcessor, AutoModel
        self.processor = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
        self.model = AutoModel.from_pretrained("facebook/dinov2-small").to(DEVICE).eval()

    @staticmethod
    def crop(frame, box, pad=0.08):
        x1, y1, x2, y2 = box
        h, w = frame.shape[:2]
        px, py = (x2 - x1) * pad, (y2 - y1) * pad
        x1, y1 = max(0, int(x1 - px)), max(0, int(y1 - py))
        x2, y2 = min(w, int(x2 + px)), min(h, int(y2 + py))
        return frame[y1:y2, x1:x2]

    @torch.no_grad()
    def __call__(self, crops):
        if not crops:
            return np.zeros((0, 384), np.float32)
        rgb = [cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in crops]
        inputs = self.processor(images=rgb, return_tensors="pt").to(DEVICE)
        out = self.model(**inputs)
        feat = torch.cat([out.last_hidden_state[:, 0], out.last_hidden_state[:, 1:].mean(1)], dim=1)
        feat = torch.nn.functional.normalize(feat, dim=1)
        return feat.cpu().numpy()


class Gallery:
    def __init__(self, embedder):
        self.embedder = embedder
        self.feats = {}
        for name in OBJECTS:
            files = sorted((GALLERY / name).glob("*.jpg"))
            if files:
                self.feats[name] = embedder([cv2.imread(str(f)) for f in files])

    def add(self, name, crops):
        folder = GALLERY / name
        folder.mkdir(parents=True, exist_ok=True)
        start = len(list(folder.glob("*.jpg")))
        for i, c in enumerate(crops):
            cv2.imwrite(str(folder / f"{start + i:03d}.jpg"), c)
        new = self.embedder(crops)
        self.feats[name] = np.concatenate([self.feats[name], new]) if name in self.feats else new

    def clear(self, name):
        for f in (GALLERY / name).glob("*.jpg"):
            f.unlink()
        self.feats.pop(name, None)

    def identify(self, feat):
        """Returns (name or None, best score, runner-up score)."""
        scores = {}
        for name, g in self.feats.items():
            s = np.sort(g @ feat)[::-1]
            scores[name] = float(s[:3].mean())  # top-3 mean: robust to one lucky view
        if not scores:
            return None, 0.0, 0.0
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        best, score = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        if score < MATCH or score - second < MARGIN:
            return None, score, second
        return best, score, second


class Smoother:
    """Per-box label voting over the last few frames so labels don't flicker."""
    def __init__(self, keep=6):
        self.tracks, self.keep = [], keep

    @staticmethod
    def iou(a, b):
        ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
        iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
        inter = ix * iy
        union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / union if union else 0

    def update(self, dets):
        new_tracks = []
        for d in dets:
            match = max(self.tracks, key=lambda t: self.iou(t["box"], d["box"]), default=None)
            votes = match["votes"] if match and self.iou(match["box"], d["box"]) > 0.3 else []
            votes = (votes + [d["name"]])[-self.keep:]
            best = max(set(votes), key=votes.count)
            d["stable"] = best if votes.count(best) >= max(2, len(votes) // 2 + 1) else None
            new_tracks.append({"box": d["box"], "votes": votes})
        self.tracks = new_tracks
        return dets


COLORS = {"tumbler": (245, 125, 220), "plant": (80, 200, 80), "clock": (0, 200, 255),
          "calendar": (255, 160, 60), "frame": (200, 120, 255)}


def draw(frame, dets):
    for d in dets:
        x1, y1, x2, y2 = d["box"]
        name = d.get("stable")
        persona = name in OBJECTS and OBJECTS[name][1]
        if not name and d["conf"] < 0.35 and not d.get("off"):
            continue  # weak unknown candidate: don't clutter the view
        color = COLORS.get(name, (150, 150, 150)) if persona else (150, 150, 150)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3 if persona else 1)
        text = f"{OBJECTS[name][0] if name else '?'} {d['score']:.2f}"
        if d.get("off"):
            text = f"{OBJECTS[d['cand']][0]}? {d['score']:.2f} ({d['off']})"
        elif not persona:
            text += f" ({d['prompt']})"
        cv2.putText(frame, text, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, .55, (20, 20, 20), 4, cv2.LINE_AA)
        cv2.putText(frame, text, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2, cv2.LINE_AA)


def main():
    import tkinter as tk
    import pi_stream

    parser = argparse.ArgumentParser()
    parser.add_argument("--webcam", type=int, default=None, help="use local webcam index instead of the Pi")
    parser.add_argument("--udp", default="127.0.0.1:5055", help="where to send recognised objects as JSON")
    parser.add_argument("--no-mirror", action="store_true", help="do not flip the camera image left-right")
    args = parser.parse_args()

    detector, embedder = Detector(), Embedder()
    gallery, smoother = Gallery(embedder), Smoother()
    gate = PositionGate()
    udp_host, udp_port = args.udp.split(":")
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    capture = None
    if args.webcam is None:
        capture = pi_stream.open_pi()
        source = pi_stream.frames(capture.stdout)
    else:
        source = pi_stream.webcam_frames(args.webcam)

    commands = queue.SimpleQueue()
    recording = {"name": None, "until": 0.0, "crops": [], "next": 0.0}

    # Remote control (for scripting/Claude): UDP 127.0.0.1:5056
    #   "record <name>" | "clear <name>" | "add <name> x1 y1 x2 y2" (register a box of the current frame)
    control = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    control.bind(("127.0.0.1", 5056))
    control.setblocking(False)
    snap = {"next": 0.0}

    shared = {"frame": None, "seq": 0, "alive": True, "dets": [], "rec_box": None, "status": ""}
    lock = threading.Lock()

    def reader():
        # Always keep only the newest camera frame: display never waits for recognition.
        for frame in source:
            if not args.no_mirror:
                frame = cv2.flip(frame, 1)  # camera image is mirrored: flip left-right
            with lock:
                shared["frame"], shared["seq"] = frame, shared["seq"] + 1
        shared["alive"] = False

    def worker():
        done = 0
        while shared["alive"]:
            with lock:
                seq, frame = shared["seq"], shared["frame"]
            if frame is None or seq == done:
                time.sleep(0.005)
                continue
            done = seq
            raw = frame.copy()
            now = monotonic()
            try:
                while True:
                    words = control.recv(1024).decode().split()
                    if words[0] == "reload":  # re-read gallery folders after editing them on disk
                        gallery.__init__(embedder)
                    elif words[0] in ("record", "clear") and words[1] in OBJECTS:
                        commands.put((words[0], words[1]))
                    elif words[0] == "add" and words[1] in OBJECTS:
                        gallery.add(words[1], [Embedder.crop(raw, tuple(map(int, words[2:6])), pad=0)])
            except (BlockingIOError, IndexError, ValueError):
                pass
            while not commands.empty():
                action, name = commands.get_nowait()
                if action == "record":
                    recording.update(name=name, until=now + 5.0, crops=[], next=0.0)
                elif action == "clear":
                    gallery.clear(name)
            dets = detector(raw)
            rec_box = None
            if recording["name"]:
                # While registering, the biggest candidate *of the right kind* is the object being shown.
                name = recording["name"]
                big = None
                if name in gallery.feats and dets:
                    # Extending an object we already know: follow whichever box looks most like it,
                    # whatever word the detector used (new angles often get odd labels).
                    feats = embedder([Embedder.crop(raw, d["box"]) for d in dets])
                    sims = (feats @ gallery.feats[name].T).max(axis=1)
                    if sims.max() >= 0.35:
                        big = dets[int(sims.argmax())]
                if big is None:
                    kind = [d for d in dets if any(w in d["prompt"] for w in KINDS[name])]
                    big = max(kind, key=lambda d: (d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1]), default=None)
                if big and now >= recording["next"]:
                    recording["crops"].append(Embedder.crop(raw, big["box"]))
                    recording["next"] = now + 0.25
                rec_box = big["box"] if big else None
                status = f"REGISTERING {OBJECTS[recording['name']][0]}: rotate slowly  "                          f"{len(recording['crops'])} views  {max(0, recording['until'] - now):.1f}s"
                if now >= recording["until"]:
                    if recording["crops"]:
                        gallery.add(recording["name"], recording["crops"])
                    recording["name"] = None
                dets = []
            else:
                feats = embedder([Embedder.crop(raw, d["box"]) for d in dets])
                gate.poll()
                for d, f in zip(dets, feats):
                    d["name"], d["score"], d["second"] = gallery.identify(f)
                    why = gate.check(d["name"], d["box"], raw.shape[1]) if d["name"] else None
                    if why:  # right look, but not where/how big our object is
                        d["off"], d["cand"], d["name"] = why, d["name"], None
                smoother.update(dets)
                # Each registered object exists once: keep only its best-scoring box.
                best = {}
                for d in dets:
                    if d.get("stable") and (d["stable"] not in best or d["score"] > best[d["stable"]]["score"]):
                        best[d["stable"]] = d
                for d in dets:
                    if d.get("stable") and best[d["stable"]] is not d:
                        d["stable"] = None
                found =[{"name": d["stable"], "box": d["box"], "score": round(d["score"], 3)}
                         for d in dets if d.get("stable")]
                rejected = [{"name": d["cand"], "box": d["box"], "score": round(d["score"], 3), "why": d["off"]}
                            for d in dets if d.get("off")]
                udp.sendto(json.dumps({"t": now, "objects": found, "rejected": rejected,
                                       "w": raw.shape[1]}).encode(),
                           (udp_host, int(udp_port)))
                status = "Found: " + (", ".join(o["name"] for o in found) or "-")
                status += f"  | gate {'on' if gate.active() else 'off (dial not running)'}"
            status += "  |  " + "  ".join(f"{k}:{len(v)}" for k, v in gallery.feats.items())
            with lock:
                shared.update(dets=dets, rec_box=rec_box, status=status)
            if now >= snap["next"]:  # live snapshot for remote inspection
                snap["next"] = now + 1.0
                shown = raw.copy()
                overlay(shown, dets, rec_box)
                cv2.imwrite(str(HERE / "live_raw.jpg"), raw)
                cv2.imwrite(str(HERE / "live.jpg"), shown)
                (HERE / "live.json").write_text(json.dumps(
                    {"status": status, "gallery": {k: len(v) for k, v in gallery.feats.items()},
                     "dets": [{k: d.get(k) for k in ("box", "conf", "prompt", "name", "score", "second", "stable", "off", "cand")}
                              for d in dets]}, indent=1))

    def overlay(frame, dets, rec_box):
        draw(frame, dets)
        if rec_box:
            x1, y1, x2, y2 = rec_box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 3)

    root = tk.Tk()
    root.title("Getting in Touch - Object ID")
    canvas = tk.Canvas(root, width=640, height=480, highlightthickness=0)
    canvas.pack()
    image = canvas.create_image(0, 0, anchor="nw")
    label = tk.Label(root, text="Loading models / connecting camera...")
    label.pack()
    buttons = tk.Frame(root)
    buttons.pack()
    for row, (name, (text, _)) in enumerate(OBJECTS.items()):
        tk.Button(buttons, text=f"Register {text}", width=28,
                  command=lambda n=name: commands.put(("record", n))).grid(row=row, column=0)
        tk.Button(buttons, text="clear", command=lambda n=name: commands.put(("clear", n))).grid(row=row, column=1)
    threading.Thread(target=reader, daemon=True).start()
    threading.Thread(target=worker, daemon=True).start()

    def refresh():
        with lock:
            frame, dets, rec_box, text = shared["frame"], list(shared["dets"]), shared["rec_box"], shared["status"]
        if frame is not None:
            frame = frame.copy()
            overlay(frame, dets, rec_box)
            _, ppm = cv2.imencode(".ppm", frame)
            canvas.photo = tk.PhotoImage(data=ppm.tobytes(), format="PPM")
            canvas.itemconfigure(image, image=canvas.photo)
            label.configure(text=text or "Loading models...")
        if not shared["alive"]:
            label.configure(text="Camera stream ended (another window using the Pi camera?)")
            return
        root.after(30, refresh)

    refresh()
    try:
        root.mainloop()
    finally:
        if capture:
            capture.terminate()


if __name__ == "__main__":
    main()
