import cv2
import pickle
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# Load model
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

# MediaPipe setup
base_options = mp_python.BaseOptions(model_asset_path='hand_landmarker.task')
options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=2)
detector = vision.HandLandmarker.create_from_options(options)

cap = cv2.VideoCapture(0)
prediction = 'Waiting...'
sentence = []

print('MediBridge running! Press Q to quit, C to clear sentence.')

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
    results = detector.detect(mp_image)

    keypoints = []
    if results.hand_landmarks:
        for hand in results.hand_landmarks:
            for lm in hand:
                keypoints.extend([lm.x, lm.y, lm.z])

    # Pad
    while len(keypoints) < 126:
        keypoints.append(0.0)

    # Predict
    if results.hand_landmarks:
        pred = model.predict([keypoints[:126]])[0]
        confidence = max(model.predict_proba([keypoints[:126]])[0])
        prediction = f'{pred.upper()} ({confidence*100:.0f}%)'

        # Add to sentence if confidence high
        if confidence > 0.7:
            if not sentence or sentence[-1] != pred:
                sentence.append(pred)
    else:
        prediction = 'No hands detected'

    # Display
    display = frame.copy()

    # Top bar - current prediction
    cv2.rectangle(display, (0, 0), (640, 70), (0, 0, 0), -1)
    cv2.putText(display, prediction, (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 0), 3)

    # Bottom bar - sentence
    cv2.rectangle(display, (0, display.shape[0]-60),
                 (display.shape[1], display.shape[0]), (0, 0, 0), -1)
    sentence_text = ' | '.join(sentence[-5:])  # show last 5 words
    cv2.putText(display, sentence_text, (10, display.shape[0]-20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

    cv2.imshow('MediBridge - Medical Sign Language', display)

    key = cv2.waitKey(25)
    if key == ord('q'):
        break
    if key == ord('c'):
        sentence = []
        print('Sentence cleared!')

cap.release()
cv2.destroyAllWindows()