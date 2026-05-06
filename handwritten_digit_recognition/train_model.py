import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt
import os

print("TensorFlow version:", tf.__version__)
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

# Normalize pixels 0-255 → 0.0-1.0
x_train = x_train.astype("float32") / 255.0
x_test  = x_test.astype("float32") / 255.0

# Add channel dimension (28,28) → (28,28,1)
x_train = np.expand_dims(x_train, -1)
x_test  = np.expand_dims(x_test, -1)

# One-hot encode labels: 5 → [0,0,0,0,0,1,0,0,0,0]
y_train_cat = keras.utils.to_categorical(y_train, 10)
y_test_cat  = keras.utils.to_categorical(y_test, 10)

print(f"Training samples: {x_train.shape[0]}")
print(f"Test samples    : {x_test.shape[0]}")
def build_model():
    model = keras.Sequential([
        keras.Input(shape=(28, 28, 1)),

        # Block 1 - detects edges and simple patterns
        layers.Conv2D(32, kernel_size=(3, 3), activation="relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),

        # Block 2 - detects complex shapes and digit parts
        layers.Conv2D(64, kernel_size=(3, 3), activation="relu"),
        layers.MaxPooling2D(pool_size=(2, 2)),

        # Flatten 2D → 1D
        layers.Flatten(),

        # Dropout prevents overfitting
        layers.Dropout(0.5),

        # Output: 10 probabilities (one per digit)
        layers.Dense(10, activation="softmax"),
    ])
    return model

model = build_model()
model.summary()
model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

history = model.fit(
    x_train, y_train_cat,
    epochs=15,
    batch_size=128,
    validation_split=0.1,
    verbose=1
)

# Evaluate on test data
test_loss, test_acc = model.evaluate(x_test, y_test_cat, verbose=0)
print(f"Test Accuracy: {test_acc * 100:.2f}%")
os.makedirs("model", exist_ok=True)
model.save("model/mnist_cnn.h5")
print("Model saved to model/mnist_cnn.h5")