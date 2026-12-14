# 감정 인식 (Emotion Recognition)

웹캠으로 얼굴을 찾고 표정을 8가지 감정(무표정, 행복, 놀람, 슬픔, 화남, 혐오, 두려움, 경멸)으로 판단합니다.
GPU 없이 CPU만으로 돌아가며, MacBook Air(Apple silicon, Python 3.9)에서 테스트했습니다.

- 얼굴 검출: OpenCV Haar cascade (`haarcascade_frontalface_default.xml`, OpenCV에 포함)
- 감정 분류: [FER+ ONNX 모델](https://github.com/onnx/models/tree/main/validated/vision/body_analysis/emotion_ferplus) (`emotion-ferplus-8.onnx`), OpenCV DNN으로 실행

## 설치

```bash
cd emotion_recognition
python3 -m venv .venv
.venv/bin/pip install --only-binary=:all: -r requirements.txt
mkdir -p models
curl -L -o models/emotion-ferplus-8.onnx \
  https://github.com/onnx/models/raw/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx
```

Python 3.9에서 버전을 고정하지 않고 `pip install opencv-python`을 하면 소스 빌드로 20분 넘게 걸립니다. `requirements.txt`의 버전을 쓰세요.

## 실행

```bash
.venv/bin/python emotion_cam.py
```

창에 얼굴 박스, 감정 이름과 확률, 8개 감정의 확률 막대가 보입니다. `q` 또는 `ESC`로 끄면 터미널에 감정 비율 요약이 나옵니다.

| 옵션 | 설명 |
|---|---|
| `--seconds N` | N초 뒤 자동 종료 |
| `--headless` | 창 없이 터미널에만 출력 |
| `--snapshot 파일.jpg` | 마지막 프레임 저장 |
| `--camera N` | 카메라 번호 (기본 0) |

## macOS 카메라 권한

처음 실행하면 macOS가 카메라 허용 팝업을 띄웁니다. 스크립트는 최대 60초 동안 허용을 기다립니다.
팝업이 안 뜨면 **터미널** 앱에서 실행하세요. 허용 후에는 시스템 설정 → 개인정보 보호 및 보안 → 카메라에 터미널이 나타납니다.

## 예시 결과 (40초)

```
=== 감정 요약 ===
무표정  (neutral): 67.4%
행복   (happiness): 21.0%
혐오   (disgust): 5.8%
화남   (anger): 5.8%
```

## 메모

- 첫 번째 얼굴의 확률은 프레임 간 평균으로 흔들림을 줄입니다.
- 나중에 `cv/user_lock/`(YuNet + SFace)과 합치면 고정된 User의 표정만 추적할 수 있습니다.
