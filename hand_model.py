import cv2
import mediapipe as mp
import numpy as np
import json
from pathlib import Path
from tensorflow.keras.models import load_model

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

mp_hands = mp.solutions.hands


def extract_features(image):

    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.6
    ) as hands:

        rgb = cv2.cvtColor(
            image, cv2.COLOR_BGR2RGB
        )

        results = hands.process(rgb)

        if not results.multi_hand_landmarks:
            return None

        hand = results.multi_hand_landmarks[0]

        points = np.array([
            [p.x, p.y, p.z]
            for p in hand.landmark
        ], dtype=np.float32)

        # Normalize landmarks
        points = points - points[0]

        scale = np.max(np.abs(points))

        if scale > 0:
            points = points / scale

        return points.flatten().reshape(1, 63)


def recognize_hand(image, mode):

    model_path = MODEL_DIR / f"{mode}_model.keras"
    labels_path = MODEL_DIR / f"{mode}_labels.json"

    features = extract_features(image)

    if features is None:
        return {
            "prediction": "No hand detected",
            "confidence": 0
        }

    if not model_path.exists() or not labels_path.exists():
        return {
            "prediction": "Model not trained yet",
            "confidence": 0
        }

    model = load_model(model_path)

    with open(labels_path, "r") as file:
        labels = json.load(file)

    prediction = model.predict(
        features, verbose=0
    )[0]

    index = int(np.argmax(prediction))

    return {
        "prediction": labels[index],
        "confidence": round(float(prediction[index]) * 100, 2)
    }