
import tensorflow as tf
import numpy as np
from PIL import Image
import os

model = tf.keras.models.load_model("model/ai_detector.keras")

folder = "dataset/test/FAKE"

images = sorted(os.listdir(folder))[:10]

correct = 0

for name in images:
    path = os.path.join(folder, name)

    img = Image.open(path).convert("RGB")
    img = img.resize((32, 32))

    arr = np.array(img, dtype=np.float32)
    arr = np.expand_dims(arr, axis=0)

    prediction = float(model.predict(arr, verbose=0)[0][0])

    result = "REAL" if prediction >= 0.5 else "AI GENERATED"

    if prediction >= 0.5:
        correct += 1

    print(name, "->", result, "| REAL probability:", round(prediction * 100, 2), "%")

print("\nCorrect predictions:", correct, "/ 10")
print("REAL image accuracy:", correct * 10, "%")
