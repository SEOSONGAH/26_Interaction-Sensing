# Getting in Touch – CV / 로봇 헤드 인수인계 (2026-12-08)

폴더: `C:\Users\MOBI\Desktop\26 interaction sensing\cv`
파이썬: `C:\Users\MOBI\Desktop\26 interaction sensing\cv\.venv\Scripts\python.exe`
(torch CUDA, transformers, opencv, mediapipe, pyserial)

## 하드웨어 구성
- Raspberry Pi 4B: `git@192.168.0.115`, SSH 키 `C:\Users\MOBI\.ssh\git_pi_codex_ed25519`
  - sudo 비밀번호는 사람이 직접 입력해야 함.
- 카메라 OV9726 USB (Pi): `/dev/v4l/by-id/usb-Suyin_HD_Camera_200910120001-video-index0`
  - SSH로 ffmpeg MJPEG를 받아서 노트북에서 처리. 640x480, 8fps.
- 서보 JX PDI-6208MG
  - Arduino Nano(CH340) **D6**으로 제어.
  - 나노는 Pi USB에 연결: `/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0`
  - Pi 소프트웨어 PWM은 지터가 심해서 나노 방식으로 바꿈.
  - 서보 외부전원 GND는 나노 GND와 공통으로 연결. 외부전원 +는 나노 5V에 연결하지 않음.
- LINSE G-19 지향성 스피커: 헤드 눈 아래 장착. 노트북 블루투스로 출력할 예정.
- Pi `vcgencmd get_throttled` = 0x50000: 과거에 저전압이 있었다는 기록.
  - Pi 어댑터를 점검해야 함.

## 파일
| 파일 | 역할 |
|---|---|
| `object_id.py` | 메인 인식 프로그램 (Tk 창) |
| `pi_stream.py` | Pi 카메라 SSH 스트림 / 웹캠 |
| `servo_dial.py` | 서보 다이얼 GUI (노트북). Pi 데몬 자동 복사·실행, Follow tumbler |
| `pi_servo_daemon.py` | Pi에서 실행. stdin → 나노 시리얼 전달 |
| `NanoServoDial/NanoServoDial.ino` | 나노 스케치. 이징, 속도 명령 |
| `servo_settings.json` | home 1509, speed 13, invert, (positions 예정) |
| `servo_follow.py` | 예전 노트북-COM 직결 follow (현재 안 씀) |
| `auto_register.py`, `wait_and_record.py` | 자동 등록 시도. 배경 물체에 오작동해서 **안 씀** |
| `gallery/<name>/*.jpg` | 물체별 등록 사진. tumbler 50장, water_bottle 비어 있음 |
| `photos/` | 텀블러 폰 사진 원본 |
| (별도) `C:\Users\MOBI\Documents\Codex\2026-10-29\referenced-chatgpt-conversation-this-is-an\outputs\pi_user_lock.py` | 손바닥으로 User 선택 + 얼굴 임베딩으로 잠금. 라이브 2인 테스트는 아직 안 함 |

## object_id.py
- 1단계: Grounding DINO tiny가 후보를 찾음 (텍스트 프롬프트 tumbler/bottle/cup/...).
- 2단계: DINOv2-small 임베딩으로 갤러리와 비교. top-3 평균 코사인, MATCH 0.58, MARGIN 0.04.
  - 측정치: 내 텀블러 0.64–0.83, 물병 0.33–0.52.
- 스레드 구조
  - reader: 최신 프레임만 유지. **좌우반전 기본 적용**, 끄려면 `--no-mirror`.
  - worker: 인식 담당.
  - Tk: 표시만 담당.
- 출력 UDP 127.0.0.1:5055
  - `{"t","objects":[{"name","box","score"}],"rejected":[...],"w"}`
  - 이름마다 가장 점수 높은 박스 1개만 보냄.
- 제어 UDP 127.0.0.1:5056: `reload` / `record <name>` / `clear <name>` / `add <name> x1 y1 x2 y2`
- 1초마다 `live.jpg`, `live_raw.jpg`, `live.json` 스냅샷을 저장 (원격 확인용).
- 실행: `$env:HF_HUB_OFFLINE='1'` 후 실행.
  - 이 설정이 없으면 모델 로딩 뒤 멈춘 적이 있음.

## 서보
- 나노 명령 (115200, 줄 단위)
  - `900–2100` → 목표 µs
  - `S1–S40` → 속도 (µs/20ms). **13이 부드러움**
  - `OFF`
  - `?` → `POS cur target speed`
- Servo Dial
  - 슬라이더, ±버튼, Home, Set Home, Release, Speed.
  - Follow tumbler (카메라가 헤드에 달려 있어 폐루프 센터링):
    - step = 0.6·err·600
    - 범위 1100–1900
    - 화면 좌우반전 후 방향이 바뀔 수 있으니 invert로 맞춤.

## 진행 중 (미완성)
1. **위치·크기 게이트**: `object_id.py`의 `PositionGate`는 넣었음.
   - `servo_settings.json`의 `positions: {"tumbler": {"pulse": 1620, "h": 120}}` 근처 각도·크기에서 잡힌 것만 인정.
   - 헤드 현재 위치는 UDP 127.0.0.1:5057 `{"pulse", "moving"}`로 받음.
   - 저장 위치가 없거나 다이얼이 꺼져 있으면 게이트도 꺼짐.
   - **TODO (servo_dial.py)**:
     - 0.2초마다 5057로 헤드 pulse와 moving 여부를 송신.
     - 물체별 "여기 저장" 버튼: 5055 메시지의 objects와 rejected 중 그 이름을 찾아 각도 = pulse + sign·err·600, h = 박스 높이로 저장.
     - 물체별 "그쪽 보기" 버튼.
2. 말하기 `say(물체, 대사)`: 저장된 각도로 회전 → 정착 대기 → TTS(edge-tts 예정, 설치 허락 필요) → 블루투스 G-19.
3. 낄낄빠빠 타이밍: User 잠금 + 이벤트(커피스틱, 마시기) + 쿨다운 + 동시 발화 금지. 판단이 어려운 신호는 단축키로 수동 입력.
4. 교수님 미팅용 폰 컨트롤러 (구현 코드와 분리): 노트북 flask 웹 → 폰 브라우저에서 서보, 물체 보기, 대사 버튼, 자유 입력 TTS.
5. 나중: Feetech STS 서보(하단 재모델링), 다른 물체 구매·등록, 프로젝터 UI, 뎁스 카메라.
