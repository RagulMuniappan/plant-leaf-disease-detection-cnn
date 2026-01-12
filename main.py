import numpy as np
import json
from tensorflow.keras.models import model_from_json
from tensorflow.keras.preprocessing import image

# Load model
with open("model.json", "r") as f:
    model = model_from_json(f.read())

model.load_weights("model.weights.h5")

# Load labels safely
with open("labels.json", "r") as f:
    class_indices = json.load(f)

labels = {v: k for k, v in class_indices.items()}

# Image
IMAGE_PATH = "check/AppleCedarRust1.JPG"

img = image.load_img(IMAGE_PATH, target_size=(128, 128))
img = image.img_to_array(img) / 255.0
img = np.expand_dims(img, axis=0)

# Predict
pred = model.predict(img)
index = np.argmax(pred)
confidence = pred[0][index]

print("Predicted class:", labels[index])
print("Confidence:", round(confidence * 100, 2), "%")