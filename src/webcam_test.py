
import cv2

cap = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

if not cap.isOpened():
    print("Camera not available")
else:
    print("Live webcam started. Press Q to quit.")

    while True:
        ret, frame = cap.read()

        if not ret:
            print("Frame not received")
            break

        cv2.imshow("Sign Language Recognition - Live Camera", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
