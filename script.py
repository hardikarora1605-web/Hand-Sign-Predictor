import cv2
import urllib.request
import os
import mediapipe as mp
import numpy as np

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense, Dropout

# ---------------------------------------------------------
# 1. Configuration & Manual Model Building
# ---------------------------------------------------------
WEIGHTS_PATH = r"model.weights.h5"

model = Sequential([
    Input(shape=(63,)),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(64, activation='relu'),
    Dropout(0.5),
    Dense(26, activation='softmax')
])

model.load_weights(WEIGHTS_PATH)
labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# ---------------------------------------------------------
# 2. MediaPipe Tasks API Setup
# ---------------------------------------------------------
task_path = 'hand_landmarker.task'
if not os.path.exists(task_path):
    print("Downloading MediaPipe Hand Landmarker model...")
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task", 
        task_path
    )
    print("Download complete!")

base_options = python.BaseOptions(model_asset_path=task_path)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
detector = vision.HandLandmarker.create_from_options(options)

# ---------------------------------------------------------
# 3. Custom Bulletproof Drawing Utility
# ---------------------------------------------------------
# We manually define the skeletal connections to completely bypass 
# MediaPipe's removed 'solutions' module.
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),      # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),      # Index finger
    (5, 9), (9, 10), (10, 11), (11, 12), # Middle finger
    (9, 13), (13, 14), (14, 15), (15, 16),# Ring finger
    (13, 17), (17, 18), (18, 19), (19, 20),# Pinky
    (0, 17)                              # Palm base
]

def draw_custom_landmarks(image, hand_landmarks):
    h, w, _ = image.shape
    
    # Draw skeletal lines
    for connection in HAND_CONNECTIONS:
        start_idx = connection[0]
        end_idx = connection[1]
        
        start_point = (int(hand_landmarks[start_idx].x * w), int(hand_landmarks[start_idx].y * h))
        end_point = (int(hand_landmarks[end_idx].x * w), int(hand_landmarks[end_idx].y * h))
        cv2.line(image, start_point, end_point, (0, 255, 0), 2)
        
    # Draw joint nodes
    for lm in hand_landmarks:
        cx, cy = int(lm.x * w), int(lm.y * h)
        cv2.circle(image, (cx, cy), 5, (0, 0, 255), cv2.FILLED)

# ---------------------------------------------------------
# 4. Video Capture & Processing
# ---------------------------------------------------------
capture = cv2.VideoCapture(0, cv2.CAP_DSHOW)

try:
    while capture.isOpened():
        ret, frame = capture.read()
        if not ret:
            print("Failed to grab frame from webcam. Exiting...")
            break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        detection_result = detector.detect(mp_image)

        if detection_result.hand_landmarks:
            for hand_landmarks in detection_result.hand_landmarks:
                features = []
                x_coords = []
                y_coords = []
                h, w, _ = frame.shape

                # Extract features
                for lm in hand_landmarks:
                    features.extend([lm.x, lm.y, lm.z])
                    x_coords.append(lm.x)
                    y_coords.append(lm.y)

                features_array = np.array([features])

                # Predict hand sign
                predictions = model.predict(features_array, verbose=0)
                predicted_class_index = np.argmax(predictions[0])
                confidence = predictions[0][predicted_class_index]
                predicted_letter = labels[predicted_class_index]

                x_min = int(min(x_coords) * w)
                y_min = int(min(y_coords) * h)

                if confidence > 0.10:
                    cv2.putText(
                        frame,
                        f"{predicted_letter} ({confidence:.2f})",
                        (x_min, max(20, y_min - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2,
                        cv2.LINE_AA
                    )

                # Use our custom native drawing function
                draw_custom_landmarks(frame, hand_landmarks)

        cv2.imshow("AI HAND SIGN RECOGNITION", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    capture.release()
    cv2.destroyAllWindows()
    detector.close()