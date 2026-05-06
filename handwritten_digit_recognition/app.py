from flask import Flask, request, jsonify, render_template
import numpy as np
import tensorflow as tf
from tensorflow import keras
from PIL import Image
import base64
import io
import re

app = Flask(__name__)

# Load trained model once at startup
model = keras.models.load_model("model/mnist_cnn.h5")
print("Model loaded successfully")

def preprocess_image(base64_str):
    # Remove header from base64 string
    base64_str = re.sub(r'^data:image/.+;base64,', '', base64_str)
    img_bytes = base64.b64decode(base64_str)

    # Open image, convert to grayscale, resize to 28x28
    img = Image.open(io.BytesIO(img_bytes)).convert("L").resize((28, 28))
    img_array = np.array(img).astype("float32") / 255.0

    # Invert: canvas is white bg + black stroke, MNIST is black bg + white stroke
    img_array = 1.0 - img_array

    # Reshape to (1, 28, 28, 1)
    img_array = img_array.reshape(1, 28, 28, 1)
    return img_array

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    img_array = preprocess_image(data["image"])

    predictions = model.predict(img_array)[0]
    digit = int(np.argmax(predictions))
    confidence = float(np.max(predictions)) * 100

    return jsonify({
        "digit": digit,
        "confidence": round(confidence, 2),
        "probabilities": [round(float(p) * 100, 2) for p in predictions]
    })

if __name__ == "__main__":
    app.run(debug=True)