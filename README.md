# ci-speech-server

Python server for a fine-tuned `wav2vec2-xls-r-300m` **binary pronunciation
classifier** (correct vs incorrect). Powers the "online" mode of the ci_speech
Flutter app, and also exports an INT8 ONNX model for the "offline" mode.

## Layout

```
app.py              FastAPI app — /health and /predict
inference.py        PronunciationClassifier + preprocessing
labels_config.json  id2label (matches training)
thresholds.json     p_correct cutoffs for excellent / good_try / retry
requirements.txt    runtime deps
requirements-export.txt   extra deps for ONNX export only
export_onnx.py      build an ONNX asset for on-device inference
Dockerfile          CPU-only container
```

The model weights (`config.json`, `model.safetensors`, `preprocessor_config.json`,
`training_args.bin`) are **not** in this repo. Place them at `model/` (the
default path used by `app.py` and `Dockerfile`):

```
ci-speech-server/
  model/
    config.json
    model.safetensors
    preprocessor_config.json
    training_args.bin
  app.py
  ...
```

`model/` is gitignored — the safetensors file is ~1.2 GB.

## Run locally (Python)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```

Test:

```bash
curl http://localhost:8000/health
curl -F audio=@some_recording.wav http://localhost:8000/predict
```

Expected response:

```json
{
  "p_correct": 0.87,
  "p_incorrect": 0.13,
  "level": "excellent",
  "predicted_label": "correct"
}
```

## Run with Docker

```bash
docker build -t ci-speech-server .
docker run --rm -p 8000:8000 ci-speech-server
```

Or mount the model at runtime (skip baking it into the image — edit the
Dockerfile to remove `COPY model/`):

```bash
docker run --rm -p 8000:8000 -v $(pwd)/model:/app/model ci-speech-server
```

Image is ~2.5 GB with the model baked in (CPU torch + transformers + safetensors).
Cold start ~10 s. CPU inference latency ~1–2 s per word on a 2-vCPU box.

## Deploy

Any host that can run a Docker container with ≥ 4 GB RAM works:

- **Render / Railway / Fly.io** — point the service at this Dockerfile.
- **A VPS (Hetzner, Linode, EC2)** — install Docker, `git clone`, `docker build`, run.
- **A university / lab server** — expose the port (or put it behind nginx).

Tighten `allow_origins` in `app.py` before going to production.

## Tuning the level thresholds

Edit `thresholds.json`. Defaults:

- `p_correct ≥ 0.80` → `"excellent"`
- `p_correct ≥ 0.50` → `"good_try"`
- else → `"retry"`

Drop these if too few kids hit `excellent`; raise them if the model is too
generous.

## Export an on-device ONNX asset

```bash
pip install -r requirements.txt -r requirements-export.txt
python export_onnx.py --sample path/to/test.wav
```

Outputs (in `onnx_out/` by default):

- `wav2vec2_int8.onnx` — INT8 dynamic-quantized, ~80–100 MB
- `labels_config.json` — copy of this repo's labels
- `inference_meta.json` — preprocessing notes
- `thresholds.json` — if present in this repo

If the smoke test reports top-1 disagreement between FP32 and INT8, fall back
to FP16 quantization (or just ship the unquantized FP32 ONNX — pass
`--keep-fp32` and rename).

## Preprocessing chain (what the server / ONNX both do)

Mirrors the training pipeline exactly:

1. `librosa.load(sr=16000)` — resample to 16 kHz mono
2. `librosa.util.normalize(speech)` — divide by max-abs (peak normalize)
3. `Wav2Vec2FeatureExtractor(padding="max_length", truncation=True, max_length=32000, do_normalize=True)` — pad/truncate to 2 s, zero-mean unit-variance

Trained on `facebook/wav2vec2-xls-r-300m` with 5-fold cross-validation, 7 epochs,
class-balanced incorrect augmentation per word.
