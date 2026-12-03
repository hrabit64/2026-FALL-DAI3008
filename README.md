# 인식 모델 v2 (추론 전용)

과제 3 시뮬레이터 전방 카메라(320×180 RGB)용 인식 모델과 실행 예제입니다. 모두 ONNX라서 PyTorch 없이 `numpy`, `opencv`, `onnxruntime`만으로 동작합니다.

## v2에서 바뀐 점 (2026-12-03, PPO 주행에 쓰는 구성)

| 항목 | v1 | v2 |
|---|---|---|
| 차선(도로) 추정 | 차선 분할 마스크 → 차선 메모리 (`LaneMemory`) | **UFLD 차선 점 + 시간 모델 D** (`LaneSeq`) — 과거 3.3초의 점을 자차 이동량으로 쌓아 화면 밖(옆·뒤)까지 추정 |
| 차량 위치 | 검출 박스 아래쪽 가운데 → 지면 | **바닥 네 꼭짓점(keypoint)** → 지면 사각형 맞춤 → 중심 위치 + 방향 (`KeypointDetector`) |
| 차선 메모리 파일 | 38k step | lane_tf_v6 (20k step) 로 교체 — v1 API 그대로 |
| 한 번에 쓰기 | `Perception` | `PerceptionV2` (도로 + 차량 + 신호등). `Perception`도 그대로 있음 |

정확도 (평가 시퀀스, 자차 옆 중앙선 위치 d / 방향 / 10·20·30 m 앞 중앙선 오차, m·도):

| | d | 방향 | 10 m | 20 m | 30 m |
|---|---|---|---|---|---|
| v1 `LaneMemory` (56 시퀀스) | 0.058 | 1.14 | 0.140 | 0.162 | 0.531 |
| v2 `LaneSeq` (56 시퀀스) | **0.048** | **0.83** | **0.054** | **0.092** | **0.247** |

이 패키지(ONNX)로 다시 잰 값(eval_v3 4 시퀀스): v1 0.061 / 1.13 / 0.154 / 0.193 / 0.664, v2 0.053 / 0.75 / 0.075 / 0.127 / 0.380 — v2 는 PyTorch 원본과 소수 셋째 자리까지 같음.

| 모델 | 파일 | 입력 | 출력 |
|---|---|---|---|
| 차선 분할 | `models/lane_seg.onnx` | 카메라 RGB | 차선 도색 마스크 (180×320, 0/1) |
| 객체 검출 (YOLO) | `models/detector.onnx` | 카메라 RGB | 차량 7종, 신호등 빨강/초록 박스 |
| 차선 메모리 | `models/lane_memory.onnx` | 차선 마스크, 차량 마스크, 이전 메모리, 자차 이동량 | 도로 모델 |
| **차량 꼭짓점** | `models/kpt_pose.onnx` (+`kpt_pose.json`) | 카메라 RGB | 차량 박스 + 바닥 꼭짓점 4개 (픽셀, 보임 확률) |
| **UFLD** | `models/ufld.onnx` (238 MB, **처음에 내려받음**) | 카메라 RGB (아래쪽 128줄) | 차선 3개 × 앵커 104개의 위치와 존재 확률 |
| **시간 차선 모델 D** | `models/lane_seq_D.onnx` | 최근 12 프레임의 UFLD 점 (현재 좌표로 옮긴 것) | 도로 모델 (`LaneMemory`와 같은 형식) |

## UFLD 내려받기 (처음 한 번)
`ufld.onnx`는 GitHub 파일 크기 제한(100 MB) 때문에 저장소에 없습니다. 팀 MLflow 모델 레지스트리(`lane-ufld` 버전 1)에서 받습니다. **게스트 계정은 따로 전달받은 것**을 쓰세요.

```bash
python download_models.py            # 계정을 물어봄 (sha256 확인 후 models/ufld.onnx 저장)
# 또는
MLFLOW_TRACKING_USERNAME=<게스트 계정> MLFLOW_TRACKING_PASSWORD=<비밀번호> python download_models.py
```
환경변수가 설정돼 있으면 `UfldLanes()` / `LaneSeq()` / `PerceptionV2()`를 처음 만들 때 자동으로 받습니다. 웹에서 받으려면 https://mlflow.hrabit64.cloud → Models → lane-ufld → Version 1 → `ufld/ufld.onnx`를 `models/`에 넣으세요.

## v2 코드에서 쓰기

```python
from perception import PerceptionV2

perc = PerceptionV2()        # models/ 자동 사용, GPU 있으면 GPU (ufld.onnx 없으면 내려받기)
perc.reset()                 # 새 주행마다
out = perc(rgb, speed_kmh, steering_deg, t)   # 10 Hz 기준, 시간 순서대로
out['road']       # {'d0','theta0','hw','kappa','lines', 'points'}  — v1 road 와 같은 형식 + UFLD 점 (3,104,2)
out['vehicles']   # [{'name','confidence','xyxy','kpt'(4,3),'xy'(m),'yaw'(rad),'n_corners','width','length'}, ...]
out['lights']     # 신호등 박스 (Detector 형식)
```

- `LaneSeq().step(rgb, speed_kmh, steering_deg, t)`: 도로만. `lane.history_points()`로 모델이 보는 과거 점(현재 좌표)을 그릴 수 있습니다.
- `UfldLanes()(rgb)`: 한 장 → `(3, 104, 2)` 지면 점. 앵커 0~63 = 3.4~45 m 앞 행 앵커, 64~103 = 열 앵커. 못 찾으면 NaN.
- `KeypointDetector()(rgb, road_yaw=None)`: 꼭짓점이 2개 이상 보이면 사각형 맞춤으로 위치·방향, 1개 이하면 `road_yaw`(예: `road_yaw_from_lines(road['lines'])`)로 방향을 정합니다. 꼭짓점 순서: 앞-오른쪽, 앞-왼쪽, 뒤-왼쪽, 뒤-오른쪽. `yaw`는 자차 진행 방향 기준(오른쪽 +).
- 속도 (이 PC, CPU 4스레드): `PerceptionV2` 약 52 ms/프레임 (GPU 는 이 패키지로 따로 재지 않음; 같은 모델로 주행할 때 RTX 5060 에서 계획 포함 약 24 ms). UFLD가 가장 무겁습니다.

### v2 주의사항
- **`LaneSeq`도 시계열입니다.** 학습 때와 같이 10 Hz로 속도·조향·시각을 같이 넣어야 과거 점이 제자리에 옮겨집니다. 프레임 간격 0.5초 초과 시 자동 초기화, 새 주행마다 `reset()`.
- 차가 충돌로 밀리거나 미끄러지면 실제 이동이 속도·조향 계산과 달라 과거 점이 번질 수 있습니다.
- 한 번도 보이지 않은 구간(출발 직후의 뒤쪽 등)은 학습 대상이 아니라 부정확합니다.
- 꼭짓점 차량 위치는 멀리(지평선 근처, 약 60 m 이상) 갈수록 부정확합니다.

## 폴더 구성

```
share_perception/
├── models/                  모델 + manifest.json (전처리 규약, sha256, PyTorch 대비 일치도); ufld.onnx 는 내려받기
├── perception/              추론 코드 (전처리, 후처리, NMS, 도로 모델 → 차선 좌표)
│   ├── models.py            LaneSegmenter, Detector, LaneMemory, Perception, raster_boxes, road_lines
│   ├── lane_seq.py          v2: UfldLanes, LaneSeq, download_ufld
│   ├── keypoints.py         v2: KeypointDetector, decode_ground, footprint_corners
│   ├── pipeline.py          v2: PerceptionV2
│   ├── camera.py            카메라 모델 (지면 좌표 ↔ 픽셀)
│   └── viz.py               예제용 (프레임 폴더 읽기, 오버레이 그리기)
├── sample/images/           샘플 시퀀스 4개 (맑음, 흐림, 해질녘, 밤; 10Hz 연속 100프레임)
│   └── <날씨>/0000.png … 0099.png, frames.csv (t, speed_kmh, steering_deg)
├── run_example.ipynb        v1 예제 노트북
├── run_example_v2.ipynb     v2 예제 노트북 (UFLD, LaneSeq, 꼭짓점, PerceptionV2; 실행 결과 포함)
├── download_models.py       ufld.onnx 내려받기
├── requirements.txt         CPU용 (모든 OS)
└── requirements-gpu.txt     NVIDIA GPU용 (Linux x86_64, Windows x64)
```

## 설치

Python 3.11 이상을 권장합니다. CPU 패키지는 3.10에서도 설치됩니다.

| 환경 | 명령 |
|---|---|
| CPU (Windows, macOS Intel/Apple Silicon, Linux) | `pip install -r requirements.txt` |
| NVIDIA GPU (Linux x86_64, Windows x64) | `pip install -r requirements-gpu.txt` |

```bash
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows (PowerShell)
.venv\Scripts\Activate.ps1

pip install -r requirements.txt        # 또는 requirements-gpu.txt
```

### OS별 주의사항
- **GPU:**
  - `onnxruntime-gpu[cuda,cudnn]`가 CUDA 13과 cuDNN 9 런타임을 pip으로 같이 설치합니다. CUDA Toolkit을 따로 설치할 필요는 없습니다.
  - NVIDIA 드라이버 **580 이상**이 필요합니다. 드라이버가 낮으면 CPU 버전을 쓰세요.
  - 코드가 시작할 때 `onnxruntime.preload_dlls()`로 pip CUDA 라이브러리를 불러옵니다. GPU를 쓸 수 없으면 자동으로 CPU로 돌아갑니다.
- **같이 설치하면 안 되는 패키지:**
  - `onnxruntime`과 `onnxruntime-gpu`는 한 환경에 같이 설치하면 안 됩니다. 바꿀 때는 기존 것을 `pip uninstall`한 뒤 설치하세요.
  - `opencv-python`과 `opencv-python-headless`도 마찬가지입니다. 이미 `opencv-python`이 있으면 그대로 써도 동작은 같습니다.
- **macOS:** CUDA가 없어서 CPU로만 실행합니다. `requirements-gpu.txt`를 써도 CPU 패키지가 설치됩니다.
- **Linux 서버 (화면 없음):** `opencv-python-headless`라서 `libGL` 같은 GUI 라이브러리가 필요 없습니다.
- **강제 지정:**
  - 실행 장치를 강제하려면 환경변수 `PERC_ORT_PROVIDER=CPUExecutionProvider`를 설정하세요.
  - CPU 스레드 수는 `PERC_ORT_THREADS`로 정합니다(기본 4).

### 확인한 환경
| 항목 | 내용 |
|---|---|
| OS, Python | Linux x86_64, Python 3.12 |
| 패키지 | onnxruntime 1.32.0 (CPU), onnxruntime-gpu 1.32.0 (CUDA 13), opencv 4.11, numpy 2.x |
| CPU 속도 | 3개 모델 합계 약 20 ms/프레임 |
| GPU 속도 (8GB 노트북 GPU) | 약 7 ms/프레임 |
| 노트북 | 새 가상환경에 `requirements.txt`만 설치한 상태에서 처음부터 끝까지 실행 확인 |

## 실행 (예제 노트북)

```bash
cd share_perception
jupyter lab run_example.ipynb        # 또는 VS Code에서 열기
```

`share_perception/` 폴더에서 열어야 import 경로가 맞습니다. 노트북 구성은 다음과 같습니다.

| 섹션 | 내용 |
|---|---|
| 1. `LaneSegmenter` | 한 장 → 차선 마스크 |
| 2. `Detector` | 한 장 → 차량, 신호등 박스 |
| 3. `LaneMemory` | 시퀀스 + 속도·조향 → 도로 모델 (`raster_boxes`로 차량 마스크 만들기 포함) |
| 4. `road_lines`, `Camera` | 도로 모델을 차선 좌표로 바꾸고 이미지에 투영, 위에서 본 그림(BEV) |
| 5. `Perception` | 세 모델을 한 번에 호출, 속도 측정, 오버레이 |

저장된 노트북에는 실행 결과(CPU 기준)가 이미 들어 있어서, 실행하지 않고 열기만 해도 볼 수 있습니다. CPU로 강제하려면 0번 셀의 `PERC_ORT_PROVIDER` 줄 주석을 푸세요.

## v1 코드에서 쓰기

```python
from perception import Perception, Camera

perc = Perception()          # models/ 폴더 자동 사용, GPU 있으면 GPU
perc.reset()                 # 새 주행(에피소드)을 시작할 때마다 호출 → 차선 메모리 초기화

out = perc(rgb, speed_kmh, steering_deg, t)   # rgb: (180,320,3) uint8 RGB, t: 초 단위 시각
out['mask']    # (180,320) uint8  차선 도색 마스크
out['boxes']   # [{'name': 'sedan', 'xyxy': [x1,y1,x2,y2], 'confidence': 0.93}, ...]  카메라 픽셀 좌표
out['road']    # {'d0', 'theta0', 'hw', 'kappa', 'lines'}
```

모델을 하나씩 쓸 수도 있습니다: `LaneSegmenter()(rgb)`, `Detector()(rgb)`, `LaneMemory().step(lane_mask, vehicle_mask, speed, steer, t)`.

### 도로 출력 (`out['road']`)
좌표계는 자차 기준입니다. 원점은 차량 중심 바로 아래 지면이고, **x는 오른쪽, y는 앞쪽**이며 단위는 m입니다.

| 키 | 의미 |
|---|---|
| `d0` | 중앙선(차로를 나누는 점선)의 가로 위치. 자차 옆(y=0) 기준, m |
| `theta0` | 중앙선 방향과 차량 진행 방향의 차이, rad |
| `hw` | 차로 반폭: 중앙선에서 도로 가장자리 선까지, m |
| `kappa` | 곡률 (1/m), y = -10 … 30 m 구간 2.5 m 간격 17개 지점 |
| `lines` | (3, 81, 2): [왼쪽 경계, 중앙선, 오른쪽 경계], y = -10 … 30 m 구간 0.5 m 간격 좌표 |

지면 좌표를 이미지 위에 그리려면 `Camera().ground_to_pixel(xy)`를 쓰면 됩니다.

### 검출 클래스
- 차량: `delivery_motorcycle`, `sport_motorcycle`, `sedan`, `suv`, `cargo_truck`, `tour_bus`, `container_trailer`
- 신호등: `traffic_light_red`, `traffic_light_green`

후처리 기준은 conf 0.25 이상, 클래스별 NMS IoU 0.5입니다.

## v1 주의사항
- **차선 메모리는 시계열 모델입니다.**
  - 프레임을 시간 순서대로 넣고, 그때의 속도(km/h)와 조향각(도)을 함께 넣어야 합니다. 이 값으로 이전 프레임과의 자차 이동량을 계산해 메모리를 옮깁니다.
  - 프레임 간격이 0.5초를 넘으면 메모리가 자동으로 초기화됩니다.
  - 새 주행을 시작할 때는 `reset()`을 호출하세요.
  - 10~25 Hz로 넣는 것을 기준으로 만들었습니다.
- **입력 이미지:** 시뮬레이터 카메라와 같은 320×180 RGB여야 합니다. 다른 크기는 예제에서 320×180으로 줄여서 넣지만, 카메라 높이나 화각이 다르면 도로 좌표가 맞지 않습니다.
- **알려진 한계:**
  - 급선회 중(회전 속도 1 rad/s 이상)에는 중앙선 방향 추정이 늦게 따라와서 7~9° 정도 틀릴 수 있습니다.
  - 차량에 차선이 오래 가려지면 정확도가 떨어집니다.
- **`perception/models.py` 수정 금지:** 전처리(레터박스 패딩 114, 1/255 정규화)는 학습할 때와 똑같이 맞춰져 있습니다. 바꾸면 결과가 달라집니다.
