import cv2
import numpy as np
from tensorflow.keras.models import load_model

model = load_model("handwritten_model.h5")

img = cv2.imread("test_images/sample.png", cv2.IMREAD_GRAYSCALE)

if img is None:
    print("Image not found")
    exit()

img = cv2.resize(img, (28, 28))
img = 255 - img   # important fix (MNIST style)
img = img / 255.0
img = img.reshape(1, 28, 28, 1)

prediction = model.predict(img)

print("Predicted Digit:", np.argmax(prediction))