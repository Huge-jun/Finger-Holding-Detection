# Finger-Holding-Detection

**MediaPipe 기반 실시간 손가락 접힘 상태 판별**

웹캠 영상에서 손의 21개 랜드마크를 추출하고, 손가락 끝과 관절 사이의 상대적인 위치 관계를 이용해 각 손가락의 접힘 여부를 판별하는 컴퓨터 비전 프로젝트입니다. 별도의 제스처 분류 모델을 학습하지 않고, 랜드마크 간 유클리드 거리 비교를 통해 5개 손가락의 상태를 실시간으로 화면에 표시합니다.

**시스템 아키텍처 설계 · 박태준**

웹캠 입력에서 MediaPipe 손 랜드마크 추출, 손가락별 거리 비교, 화면 표시까지의 처리 흐름을 설계했습니다.

## 주요 기능

- MediaPipe Hands를 이용한 실시간 손 검출 및 추적
- 손의 21개 랜드마크 및 연결선 시각화
- 엄지, 검지, 중지, 약지, 소지의 개별 접힘 상태 판별
- OpenCV 기반 카메라 영상 처리 및 판별 결과 표시

## 손 랜드마크

![MediaPipe Hands의 21개 랜드마크](https://raw.githubusercontent.com/Huge-jun/Finger-Holding-Detection/bc5ac256c24609507cec9d4641e7c6c5c4c38534/hand_landmarks.webp)

MediaPipe Hands는 손목을 기준으로 각 손가락의 관절과 끝점을 포함한 21개의 랜드마크를 제공합니다. 본 프로젝트에서는 깊이 좌표를 사용하지 않고 정규화된 이미지 좌표 `x`, `y`를 이용합니다.

## 손가락 접힘 판별 알고리즘

### 1. 유클리드 거리 계산

두 랜드마크 A와 B의 2차원 좌표 간 거리를 계산합니다.

$$
d(A,B)=\sqrt{(x_A-x_B)^2+(y_A-y_B)^2}
$$

### 2. 랜드마크 비교

검지부터 소지까지는 손목(WRIST)에서 손가락 끝(TIP)까지의 거리와 손목에서 중간 관절(PIP)까지의 거리를 비교합니다. 엄지는 다른 손가락과 움직이는 구조가 다르므로 소지 MCP를 기준점으로 사용합니다.

| 손가락 | 기준점 | 끝점 (TIP) | 비교 관절 |
| --- | --- | --- | --- |
| 엄지 (Thumb) | PINKY_MCP (17) | THUMB_TIP (4) | THUMB_CMC (1) |
| 검지 (Index) | WRIST (0) | INDEX_FINGER_TIP (8) | INDEX_FINGER_PIP (6) |
| 중지 (Middle) | WRIST (0) | MIDDLE_FINGER_TIP (12) | MIDDLE_FINGER_PIP (10) |
| 약지 (Ring) | WRIST (0) | RING_FINGER_TIP (16) | RING_FINGER_PIP (14) |
| 소지 (Pinky) | WRIST (0) | PINKY_TIP (20) | PINKY_PIP (18) |

판별 조건은 다음과 같습니다.

```python
def fold_finger(wrist, tip, mcp):
    if two_point_distance(wrist, tip) < two_point_distance(wrist, mcp):
        return "fold"
    return "----"
```

- `fold`: 손가락이 접힌 상태
- `----`: 손가락이 접히지 않은 상태

판별 결과는 엄지 → 검지 → 중지 → 약지 → 소지 순서의 튜플로 반환합니다.

## 동작 흐름

```mermaid
flowchart TD
    A[웹캠 영상 수신] --> B[좌우 반전 및 RGB 변환]
    B --> C[MediaPipe Hands]
    C --> D{손 검출 여부}
    D -->|검출| E[랜드마크 추출]
    E --> F[손가락별 거리 비교]
    F --> G[랜드마크 및 접힘 상태 표시]
    D -->|미검출| H[영상 표시]
    G --> H
    H --> A
```

## 기술 스택

| 기술 | 역할 |
| --- | --- |
| Python | 프로그램 구현 |
| OpenCV | 카메라 영상 수신, 색상 변환 및 결과 시각화 |
| MediaPipe Hands | 손 검출, 추적 및 랜드마크 추출 |
| math | 유클리드 거리 계산 |
| imutils | 출력 영상 크기 조정 |
| NumPy | 코드에서 가져오는 수치 연산 라이브러리 |

## 실행 방법

Python 3.10 또는 3.11 환경과 웹캠이 필요합니다. 현재 코드는 MediaPipe의 기존 `mp.solutions.hands` API를 사용하므로 해당 API를 지원하는 버전을 설치합니다.

```bash
git clone https://github.com/Huge-jun/Finger-Holding-Detection.git
cd Finger-Holding-Detection
pip install "mediapipe==0.10.21" "numpy<2" "opencv-contrib-python==4.11.0.86" imutils
python finger_holding_detection.py
```

- 기본 카메라 장치: `cv2.VideoCapture(0)`
- 인식 손 개수: 최대 1개
- 검출 및 추적 신뢰도 임계값: 0.5
- 종료: ESC 키

## 프로젝트 구조

| 경로 | 설명 |
| --- | --- |
| [finger_holding_detection.py](finger_holding_detection.py) | 손 랜드마크 추출 및 접힘 판단 코드 |

## 제한 사항

- 2차원 좌표의 거리 관계를 기반으로 판별하므로 손의 회전, 카메라 시점 및 가려짐에 따라 결과가 달라질 수 있습니다.
- 별도의 물체 검출 없이 손가락의 접힘 여부만 판별합니다. 실제 물체를 쥐고 있는지에 대한 직접적인 판정은 수행하지 않습니다.
- 한 번에 한 손만 추적하도록 설정되어 있습니다.
