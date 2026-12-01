import cv2
import mediapipe as mp
import numpy as np

mp_face = mp.solutions.face_mesh

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]


def calculate_ear(eye):

    vertical1 = np.linalg.norm(eye[1] - eye[5])
    vertical2 = np.linalg.norm(eye[2] - eye[4])

    horizontal = np.linalg.norm(eye[0] - eye[3])

    if horizontal == 0:
        return 0

    return (vertical1 + vertical2) / (2 * horizontal)


def recognize_blink(image):

    with mp_face.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.6
    ) as face_mesh:

        rgb = cv2.cvtColor(
            image, cv2.COLOR_BGR2RGB
        )

        results = face_mesh.process(rgb)

        if not results.multi_face_landmarks:
            return {
                "prediction": "No face detected"
            }

        face = results.multi_face_landmarks[0]

        height, width, _ = image.shape

        points = np.array([
            [p.x * width, p.y * height]
            for p in face.landmark
        ])

        left_eye = points[LEFT_EYE]
        right_eye = points[RIGHT_EYE]

        left_ear = calculate_ear(left_eye)
        right_ear = calculate_ear(right_eye)

        ear = (left_ear + right_ear) / 2

        if ear < 0.20:
            state = "Eye Closed"
        else:
            state = "Eyes Open"

        return {
            "prediction": state,
            "eye_aspect_ratio": round(float(ear), 3)
        }