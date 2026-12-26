# Flower Classifier: Trained Model, Served

MobileNetV2 (frozen backbone + new head) trained on 450 flower images (daisy, roses, tulips), saved to disk and served through a command-line script and a Gradio web app.

## Results
- Test accuracy (150 held-out images): **XX.XX%** (reloaded from the saved file)
- Best checkpoint: epoch X (lowest validation loss)
- Inference time, single image, Colab CPU, batch size 1:
  - Cold first call: XXXX ms
  - Warm median: XX ms (mean XX ms, 95th percentile XX ms)

## Repo contents
- `model/flower_model.keras`: best model (lowest validation loss)
- `model/class_names.json`: label order
- `predict.py`: command-line inference
- `app.py`: Gradio web app
- `sample_daisy.jpg`: example image
- `training.ipynb`: notebook that trained the model

## Usage
```bash
pip install -r requirements.txt
python predict.py sample_daisy.jpg
```
Example output:
```
Prediction: daisy (XX.X% confidence)
Inference time: XX.X ms
```
Web app: `python app.py`, then open the local URL it prints.

## Notes
- Single training run, fixed seed 42, so numbers shift slightly between retrains.
- Timing measured with `time.perf_counter()` over 50 calls after 5 warm-up calls, on CPU.
- Small classifier trained on 450 images, so confidence on individual photos can be modest.
