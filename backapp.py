from flask import Flask, request, jsonify
import cv2
import numpy as np

from backend.hand_model import recognize_hand
from backend.blink import recognize_blink

app = Flask(__name__)


@app.route("/")
def home():
    return "Multimodal Communication Backend is Running!"


def receive_image():

    if "image" not in request.files:
        return None

    file = request.files["image"]

    image_data = np.frombuffer(
        file.read(), dtype=np.uint8
    )

    image = cv2.imdecode(
        image_data, cv2.IMREAD_COLOR
    )

    return image


@app.route("/api/gesture", methods=["POST"])
def gesture():

    image = receive_image()

    if image is None:
        return jsonify({"error": "No image received"}), 400

    result = recognize_hand(image, "gesture")

    return jsonify(result)


@app.route("/api/sign", methods=["POST"])
def sign():

    image = receive_image()

    if image is None:
        return jsonify({"error": "No image received"}), 400

    result = recognize_hand(image, "sign")

    return jsonify(result)


@app.route("/api/blink", methods=["POST"])
def blink():

    image = receive_image()

    if image is None:
        return jsonify({"error": "No image received"}), 400

    result = recognize_blink(image)

    return jsonify(result)


if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )