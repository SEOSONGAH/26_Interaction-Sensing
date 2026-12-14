# 26 Interaction Sensing – Getting in Touch

Code for the interaction-sensing robot (Raspberry Pi head with a camera, a servo, and a G-19 parametric speaker).
Start with [`cv/HANDOFF.md`](cv/HANDOFF.md). It explains the hardware, every file, the settings, and the TODO list.

- `cv/object_id.py`: recognises our objects (tumbler, …) and rejects look-alikes. Uses Grounding DINO + DINOv2 gallery.
- `cv/servo_dial.py`: servo dial GUI. It runs `cv/pi_servo_daemon.py`, which sends commands to the Arduino Nano running `cv/NanoServoDial/NanoServoDial.ino`.
- `cv/user_lock/`: palm selection + face-embedding user lock (YuNet + SFace).
  - Its models (`face_detection_yunet_2023mar.onnx`, `face_recognition_sface_2021dec.onnx`) come from the OpenCV Zoo. Put them in `cv/work/models/`.
- `emotion_recognition/`: webcam face detection + 8-class emotion recognition (OpenCV Haar + FER+), CPU only. See its README (Korean).
- `cv/gallery/`: registered object crops.
- `cv/photos/`: phone photos of the tumbler.

Not in the repo: the Python venv, model weights, and the 3D modeling files.
