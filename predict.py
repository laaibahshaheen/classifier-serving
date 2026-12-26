import sys, json, time
import numpy as np
import keras
from PIL import Image

MODEL_PATH = "model/flower_model.keras"
NAMES_PATH = "model/class_names.json"


def load():
    model = keras.models.load_model(MODEL_PATH)
    with open(NAMES_PATH) as f:
        names = json.load(f)
    model.predict(np.zeros((1, 160, 160, 3), dtype="float32"), verbose=0)
    return model, names


def classify(model, names, img):
    img = img.convert("RGB").resize((160, 160))
    x = np.expand_dims(np.array(img, dtype="float32"), 0)
    t0 = time.perf_counter()
    probs = model.predict(x, verbose=0)[0]
    ms = (time.perf_counter() - t0) * 1000
    i = int(np.argmax(probs))
    return names[i], float(probs[i]), ms, {n: float(p) for n, p in zip(names, probs)}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python predict.py path/to/image.jpg")
    model, names = load()
    label, conf, ms, _ = classify(model, names, Image.open(sys.argv[1]))
    print(f"Prediction: {label} ({conf * 100:.1f}% confidence)")
    print(f"Inference time: {ms:.1f} ms")
