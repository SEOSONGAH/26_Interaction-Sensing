"""웹캠으로 얼굴을 찾고 감정을 판단해서 화면에 보여줍니다.

실행:  .venv/bin/python emotion_cam.py          (q 또는 ESC로 종료)
옵션:  --seconds N   N초 뒤 자동 종료하고 요약 출력
       --headless    창 없이 터미널에만 결과 출력
       --snapshot P  마지막 프레임을 P에 저장
"""
import argparse
import collections
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
MODEL = HERE / "models" / "emotion-ferplus-8.onnx"

# FER+ 모델 출력 순서
LABELS = ["neutral", "happiness", "surprise", "sadness", "anger", "disgust", "fear", "contempt"]
KO = {
    "neutral": "무표정", "happiness": "행복", "surprise": "놀람", "sadness": "슬픔",
    "anger": "화남", "disgust": "혐오", "fear": "두려움", "contempt": "경멸",
}
COLORS = {
    "neutral": (200, 200, 200), "happiness": (0, 220, 0), "surprise": (0, 220, 255),
    "sadness": (255, 120, 0), "anger": (0, 0, 255), "disgust": (0, 140, 70),
    "fear": (200, 0, 200), "contempt": (120, 120, 255),
}


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def classify(net, gray, box):
    x, y, w, h = box
    # 얼굴 영역을 조금 넓혀서 자름
    pad = int(0.1 * w)
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(gray.shape[1], x + w + pad), min(gray.shape[0], y + h + pad)
    face = cv2.resize(gray[y0:y1, x0:x1], (64, 64)).astype(np.float32)
    net.setInput(face.reshape(1, 1, 64, 64))
    return softmax(net.forward()[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=0)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--snapshot", type=str, default="")
    args = ap.parse_args()

    net = cv2.dnn.readNetFromONNX(str(MODEL))
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    # 첫 실행 때 macOS가 카메라 허용 팝업을 띄우는 동안 기다렸다가 다시 시도
    cap = cv2.VideoCapture(args.camera)
    wait_start = time.time()
    while not cap.isOpened() and time.time() - wait_start < 60:
        print("카메라 허용을 기다리는 중... (팝업이 뜨면 '허용'을 눌러 주세요)", flush=True)
        time.sleep(3)
        cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("카메라를 열 수 없습니다. 시스템 설정 > 개인정보 보호 및 보안 > 카메라에서 "
              "터미널(또는 Claude) 앱을 허용했는지 확인하세요.")
        return

    counts = collections.Counter()
    smooth = None
    start = time.time()
    last_print = 0
    frame = None
    while True:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.05)
            if time.time() - start > 5 and frame is None:
                print("카메라 프레임을 받지 못했습니다 (권한 문제일 수 있음).")
                break
            continue
        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, 1.2, 5, minSize=(80, 80))

        for i, box in enumerate(faces):
            probs = classify(net, gray, box)
            if i == 0:  # 가장 먼저 잡힌 얼굴은 흔들림 줄이기
                smooth = probs if smooth is None else 0.6 * smooth + 0.4 * probs
                probs = smooth
            top = int(np.argmax(probs))
            label = LABELS[top]
            counts[label] += 1
            x, y, w, h = box
            c = COLORS[label]
            cv2.rectangle(frame, (x, y), (x + w, y + h), c, 2)
            cv2.putText(frame, f"{label} {probs[top]*100:.0f}%", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, c, 2)
            # 확률 막대
            for j, (lab, p) in enumerate(zip(LABELS, probs)):
                yy = y + h + 18 + j * 16
                cv2.rectangle(frame, (x, yy - 10), (x + int(p * 120), yy), COLORS[lab], -1)
                cv2.putText(frame, lab, (x + 125, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

            if time.time() - last_print > 1:
                last_print = time.time()
                print(f"[{time.strftime('%H:%M:%S')}] 얼굴 {len(faces)}개 · 감정: {KO[label]}({label}) {probs[top]*100:.0f}%", flush=True)

        if not args.headless:
            cv2.imshow("Face Emotion (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
        if args.seconds and time.time() - start > args.seconds:
            break

    if args.snapshot and frame is not None:
        cv2.imwrite(args.snapshot, frame)
    cap.release()
    cv2.destroyAllWindows()

    total = sum(counts.values())
    print("\n=== 감정 요약 ===")
    if not total:
        print("얼굴이 감지되지 않았습니다.")
    for lab, n in counts.most_common():
        print(f"{KO[lab]:<4} ({lab}): {n/total*100:.1f}%")


if __name__ == "__main__":
    main()
