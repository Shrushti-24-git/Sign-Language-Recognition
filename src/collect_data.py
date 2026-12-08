
import cv2
import mediapipe as mp
import numpy as np
import os
import time

# MediaPipe setup
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Dataset settings
SEQUENCE_LENGTH = 30
DATA_PATH = "dataset/processed"

# Ask for sign name
label = input("Enter sign name (example: HELLO): ").strip().upper()

if not label:
    print("Please enter a valid sign name.")
    exit()

save_path = os.path.join(DATA_PATH, label)
os.makedirs(save_path, exist_ok=True)

# Camera setup
cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

if not cap.isOpened():
    print("Camera not available")
    exit()

print(f"\nSign: {label}")
print("Press S to start recording a sample.")
print("Press Q to quit.")

sample_count = len([
    name for name in os.listdir(save_path)
    if name.endswith(".npy")
])

while True:
    ret, frame = cap.read()

    if not ret:
        print("Frame not received")
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    landmarks_data = np.zeros(126, dtype=np.float32)

    if results.multi_hand_landmarks:
        for hand_index, hand_landmarks in enumerate(
            results.multi_hand_landmarks[:2]
        ):
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            hand_data = []

            for landmark in hand_landmarks.landmark:
                hand_data.extend([
                    landmark.x,
                    landmark.y,
                    landmark.z
                ])

            start = hand_index * 63
            landmarks_data[start:start + 63] = hand_data

    cv2.putText(
        frame,
        f"Sign: {label} | Samples: {sample_count}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.imshow("Sign Language Data Collection", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('s'):
        sequence = []

        print("\nGet ready...")
        time.sleep(1)

        print("Recording started!")

        for _ in range(SEQUENCE_LENGTH):
            ret, frame = cap.read()

            if not ret:
                break

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)

            frame_data = np.zeros(126, dtype=np.float32)

            if results.multi_hand_landmarks:
                for hand_index, hand_landmarks in enumerate(
                    results.multi_hand_landmarks[:2]
                ):
                    mp_drawing.draw_landmarks(
                        frame,
                        hand_landmarks,
                        mp_hands.HAND_CONNECTIONS
                    )

                    hand_data = []

                    for landmark in hand_landmarks.landmark:
                        hand_data.extend([
                            landmark.x,
                            landmark.y,
                            landmark.z
                        ])

                    start = hand_index * 63
                    frame_data[start:start + 63] = hand_data

            sequence.append(frame_data)

            cv2.putText(
                frame,
                f"Recording: {len(sequence)}/{SEQUENCE_LENGTH}",
                (10, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

            cv2.imshow("Sign Language Data Collection", frame)
            cv2.waitKey(1)

        if len(sequence) == SEQUENCE_LENGTH:
            sample_count += 1

            file_path = os.path.join(
                save_path,
                f"{label}_{sample_count}.npy"
            )

            np.save(file_path, np.array(sequence))

            print(f"Saved sample {sample_count}")

    elif key == ord('q'):
        break

cap.release()
hands.close()
cv2.destroyAllWindows()

print(f"\nCollection finished. Total samples: {sample_count}")
