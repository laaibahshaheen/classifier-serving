import gradio as gr
from predict import load, classify

model, names = load()


def run(img):
    label, conf, ms, probs = classify(model, names, img)
    return probs, f"{label} | inference time: {ms:.1f} ms"


gr.Interface(
    fn=run,
    inputs=gr.Image(type="pil"),
    outputs=[gr.Label(num_top_classes=3), gr.Textbox(label="Result")],
    title="Flower Classifier (daisy / roses / tulips)",
).launch()
