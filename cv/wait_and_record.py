"""Wait until a held object that is NOT recognised as `exclude` appears, then record it as `name`."""
import json, socket, sys, time
from pathlib import Path
name, exclude = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else ""
live = Path(__file__).with_name("live.json")
seen = 0
while seen < 2:
    try:
        dets = json.loads(live.read_text())["dets"]
    except Exception:
        dets = []
    big = [d for d in dets if (d["box"][2]-d["box"][0])*(d["box"][3]-d["box"][1]) > 0.04*640*480
           and d.get("stable") != exclude and d.get("name") != exclude
           and any(w in d["prompt"] for w in ("bottle", "tumbler", "cup", "mug"))]
    seen = seen + 1 if big else 0
    time.sleep(1)
socket.socket(2, 2).sendto(f"record {name}".encode(), ("127.0.0.1", 5056))
print("recording", name, flush=True)
time.sleep(7)
print("done", json.loads(live.read_text())["gallery"], flush=True)
