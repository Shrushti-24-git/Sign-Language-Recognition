
import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf

from collections import deque
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

# Load trained model and classes
model = tf.keras.models.load_model(
    MODEL_DIR / "best_model.keras"
)

classes = np.load(
    MODEL_DIR / "classes.npy",
    allow_pickle=True
)

# MediaPipe setup
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Store 30 frames
sequence = deque(maxlen=30)

# Open Mac webcam
cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

if not cap.isOpened():
    print("Error: Webcam could not be opened.")
    exit()

print("Real-Time Sign Recognition Started!")
print("Show a sign in front of the camera.")
print("Press Q to quit.")

predicted_sign = "Collecting frames..."
confidence = 0.0
frame_count = 0

try:
    while True:
        ret, frame = cap.read()

        if not ret:
            print("Unable to read webcam frame.")
            break

        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        results = hands.process(rgb_frame)

        # 126 landmark features
        frame_data = np.zeros(126, dtype=np.float32)

        if results.multi_hand_landmarks:
            for hand_index, hand_landmarks in enumerate(
                results.multi_hand_landmarks[:2]
            ):
                hand_data = []

                for landmark in hand_landmarks.landmark:
                    hand_data.extend([
                        landmark.x,
                        landmark.y,
                        landmark.z
                    ])

                start = hand_index * 63
                frame_data[start:start + 63] = hand_data

                mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

        sequence.append(frame_data)
        frame_count += 1

        # Predict after collecting 30 frames
        if len(sequence) == 30 and frame_count % 5 == 0:
            input_data = np.array(
                sequence,
                dtype=np.float32
            ).reshape(1, 30, 126)

            prediction = model.predict(
                input_data,
                verbose=0
            )

            predicted_index = np.argmax(prediction[0])

            predicted_sign = str(
                classes[predicted_index]
            )

            confidence = float(
                prediction[0][predicted_index]
            ) * 100

        # Display prediction
        cv2.rectangle(
            frame,
            (10, 10),
            (650, 100),
            (0, 0, 0),
            -1
        )

        cv2.putText(
            frame,
            f"Sign: {predicted_sign}",
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Confidence: {confidence:.2f}%",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.imshow(
            "Indian Sign Language Recognition",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    hands.close()
    cv2.destroyAllWindows()
    print("Webcam closed.")
