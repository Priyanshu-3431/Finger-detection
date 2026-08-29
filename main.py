import cv2
import mediapipe as mp
import pyttsx3
import time

# ------------------- Text to Speech -------------------
engine = pyttsx3.init()
engine.setProperty("rate", 150)

# ------------------- MediaPipe -------------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

# Finger tip landmark IDs
tip_ids = [4, 8, 12, 16, 20]

# ------------------- Webcam -------------------
cap = cv2.VideoCapture(0)

last_count = -1
last_time = 0

words = ["Zero", "One", "Two", "Three", "Four", "Five"]

while True:
    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    finger_count = 0

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            h, w, c = frame.shape

            lm = []

            for id, landmark in enumerate(hand_landmarks.landmark):
                cx = int(landmark.x * w)
                cy = int(landmark.y * h)

                lm.append((cx, cy))

            fingers = []

            # Thumb
            if lm[4][0] > lm[3][0]:
                fingers.append(1)
            else:
                fingers.append(0)

            # Index to Pinky
            for i in range(1, 5):

                if lm[tip_ids[i]][1] < lm[tip_ids[i]-2][1]:
                    fingers.append(1)
                else:
                    fingers.append(0)

            finger_count = fingers.count(1)

    # Speak only when count changes
    if finger_count != last_count and time.time() - last_time > 1:
        engine.say(words[finger_count])
        engine.runAndWait()
        last_count = finger_count
        last_time = time.time()

    # Display
    cv2.rectangle(frame, (20, 20), (260, 120), (0, 255, 0), -1)

    cv2.putText(
        frame,
        f"Finger Count : {finger_count}",
        (30, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 0),
        2
    )

    cv2.imshow("Finger Counter", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()