import cv2
import mediapipe as mp
import numpy as np
import math
import imutils


mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils



hands = mp_hands.Hands(
    static_image_mode=False,           # 실시간 감지 (정적인 이미지 아님)
    max_num_hands=1,                   # 한 번에 최대 1개의 손만 인식
    min_detection_confidence=0.5,      # 손 감지 신뢰도 임계값 (0.5 이상일 때만 감지)
    min_tracking_confidence=0.5        # 추적 정확도 신뢰도 (트래킹에 대한 임계값)
)


# 두 개의 랜드마크 포인트 간의 거리(유클리드 거리)를 계산하는 함수
def two_point_distance(point_one, point_two):
    return math.sqrt(math.pow((point_one.x - point_two.x), 2) + math.pow((point_one.y - point_two.y), 2))


# 손목(wrist)과 손가락 끝(tip), 그리고 중간 관절(mcp 또는 pip)을 비교해서 판별
def fold_finger(wrist, tip, mcp):
    if two_point_distance(wrist, tip) < two_point_distance(wrist, mcp):
        return "fold"  # 접힌 상태
    else:
        return "----"  # 접히지 않은 상태


# 손 제스처 인식 함수 - 각 손가락이 접혔는지 여부를 판단하여 반환
def recognize_gesture(hand_landmarks):
    landmarks = hand_landmarks.landmark

    wrist = landmarks[mp_hands.HandLandmark.WRIST]
    thumb_tip = landmarks[mp_hands.HandLandmark.THUMB_TIP]
    index_tip = landmarks[mp_hands.HandLandmark.INDEX_FINGER_TIP]
    middle_tip = landmarks[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
    ring_tip = landmarks[mp_hands.HandLandmark.RING_FINGER_TIP]
    pinky_tip = landmarks[mp_hands.HandLandmark.PINKY_TIP]

    pinky_mcp = landmarks[mp_hands.HandLandmark.PINKY_MCP]
    thumb_cmc = landmarks[mp_hands.HandLandmark.THUMB_CMC]
    index_pip = landmarks[mp_hands.HandLandmark.INDEX_FINGER_PIP]
    middle_pip = landmarks[mp_hands.HandLandmark.MIDDLE_FINGER_PIP]
    ring_pip = landmarks[mp_hands.HandLandmark.RING_FINGER_PIP]
    pinky_pip = landmarks[mp_hands.HandLandmark.PINKY_PIP]

    # 각 손가락의 접힘 상태 판단
    thumb = fold_finger(pinky_mcp, thumb_tip, thumb_cmc)
    index = fold_finger(wrist, index_tip, index_pip)
    middle = fold_finger(wrist, middle_tip, middle_pip)
    ring = fold_finger(wrist, ring_tip, ring_pip)
    pinky = fold_finger(wrist, pinky_tip, pinky_pip)


    return (thumb, index, middle, ring, pinky)



cap = cv2.VideoCapture(0)

while cap.isOpened():
    success, image = cap.read()
    if not success:
        print("카메라에서 이미지를 읽을 수 없습니다.")
        break

    image = cv2.flip(image, 1)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


    results = hands.process(image_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:

            mp_drawing.draw_landmarks(
                image, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            fold = recognize_gesture(hand_landmarks)
            cv2.putText(image, f'Fold: {fold}', (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)

    image = imutils.resize(image, width=1000)

    cv2.imshow('Hand Gesture Recognition', image)

    if cv2.waitKey(5) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
