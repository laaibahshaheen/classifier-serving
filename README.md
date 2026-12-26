# Flower Classifier: Trained Model, Served

MobileNetV2 (frozen backbone + new classification head) trained on 450 flower images (daisy, roses, tulips), saved to disk, and served through a command-line script and a Gradio web app.

## Results
- Test accuracy (150 held-out images): **90.67%** (reloaded from the saved model file)
- Best checkpoint: epoch 9 of 10 (lowest validation loss, 0.3041)
- Inference time, single image, Colab CPU, batch size 1:
  - Cold first call: 1182 ms
  - Warm median: **100 ms** (mean 127.8 ms, 95th percentile 226.8 ms)

## Dataset
3 classes (daisy, roses, tulips) subsampled from the public TensorFlow flower photos set: 150 train / 50 validation / 50 test images per class (450 / 150 / 150 images). The notebook downloads and splits the data automatically with a fixed seed (42).

## Repo contents
- `model/flower_model.keras`: best model (lowest validation loss)
- `model/class_names.json`: label order (daisy, roses, tulips)
- `predict.py`: command-line inference script
- `app.py`: Gradio web app
- `requirements.txt`: dependencies
- `sample_daisy.jpg`: example image
- `training.ipynb`: notebook that trained and saved the model

## Usage
```bash
pip install -r requirements.txt
python predict.py sample_daisy.jpg
```
Example output:
```
Prediction: daisy (99.9% confidence)
Inference time: 148.0 ms
```
Web app: run `python app.py` and open the local URL it prints.

## Decisions I made
- **MobileNetV2 with a frozen backbone:** with only 450 images, a pretrained backbone generalizes far better than training from scratch, and only 3,843 weights need training.
- **Checkpoint on validation loss:** `ModelCheckpoint(save_best_only=True)` keeps the best epoch, not the last one.
- **Median inference time:** a few slow calls skew the mean, so the median after warm-up is reported, with the cold call listed separately.

## Notes
- Single training run, fixed seed 42. Retraining shifts accuracy and timings slightly.
- Timing measured with `time.perf_counter()` over 50 calls after 5 warm-up calls, on CPU.
- Small classifier trained on 450 images, so confidence on individual photos can be modest.
