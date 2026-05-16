"""
Export the fine-tuned wav2vec2 binary classifier to ONNX and INT8-quantize it
for on-device inference (e.g. bundling into the Flutter app via onnxruntime).

Usage:
    pip install -r requirements.txt -r requirements-export.txt
    python export_onnx.py --sample path/to/test.wav

Outputs (default --out-dir = onnx_out/):
    onnx_out/wav2vec2_int8.onnx    quantized model
    onnx_out/labels_config.json    label mapping (copy of repo's)
    onnx_out/inference_meta.json   preprocessing notes for the consumer

If INT8 disagrees with the FP32 PyTorch model on too many samples, prefer the
unquantized .onnx (pass --keep-fp32) or re-quantize to FP16 instead.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification


SAMPLE_RATE = 16000
MAX_LENGTH = 32000


def export_fp32_onnx(model_dir: Path, out_path: Path) -> None:
    """Export a fixed-length wav2vec2 classifier to ONNX with dynamic batch."""
    model = AutoModelForAudioClassification.from_pretrained(model_dir)
    model.eval()
    dummy = torch.zeros(1, MAX_LENGTH, dtype=torch.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (dummy,),
        out_path.as_posix(),
        input_names=["input_values"],
        output_names=["logits"],
        dynamic_axes={
            "input_values": {0: "batch"},
            "logits": {0: "batch"},
        },
        opset_version=17,
        do_constant_folding=True,
    )


def quantize(fp32_path: Path, int8_path: Path) -> None:
    """Dynamic INT8 quantization of linear/attention weights."""
    quantize_dynamic(
        model_input=fp32_path.as_posix(),
        model_output=int8_path.as_posix(),
        weight_type=QuantType.QInt8,
    )


def smoke_test(
    model_dir: Path,
    onnx_path: Path,
    sample_wav: Path | None,
) -> None:
    """Compare PyTorch FP32 vs ONNX-quantized predictions on one sample."""
    if sample_wav is None or not sample_wav.exists():
        print("[smoke] no sample wav provided — skipping")
        return

    import librosa
    import onnxruntime as ort

    speech, _ = librosa.load(sample_wav.as_posix(), sr=SAMPLE_RATE, mono=True)
    speech = librosa.util.normalize(speech).astype(np.float32)
    extractor = AutoFeatureExtractor.from_pretrained(model_dir)
    inputs = extractor(
        speech,
        sampling_rate=SAMPLE_RATE,
        return_tensors="np",
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH,
    )
    input_values = inputs.input_values.astype(np.float32)

    torch_model = AutoModelForAudioClassification.from_pretrained(model_dir).eval()
    with torch.no_grad():
        torch_logits = torch_model(
            input_values=torch.from_numpy(input_values)
        ).logits.numpy()
    torch_probs = _softmax(torch_logits[0])

    session = ort.InferenceSession(onnx_path.as_posix())
    (onnx_logits,) = session.run(None, {"input_values": input_values})
    onnx_probs = _softmax(onnx_logits[0])

    print(f"[smoke] file: {sample_wav.name}")
    print(f"[smoke] torch FP32  probs: {torch_probs}")
    print(f"[smoke] onnx INT8   probs: {onnx_probs}")
    if np.argmax(torch_probs) != np.argmax(onnx_probs):
        print("[smoke] WARNING: top-1 disagreement — consider FP16 instead of INT8")
    else:
        diff = float(abs(torch_probs - onnx_probs).max())
        print(f"[smoke] top-1 agrees, max prob diff = {diff:.4f}")


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max())
    return e / e.sum()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="model")
    parser.add_argument("--labels-config", default="labels_config.json")
    parser.add_argument(
        "--out-dir", default="onnx_out",
        help="Directory to write the ONNX model + labels/meta JSONs.",
    )
    parser.add_argument(
        "--sample", default=None, help="Path to a WAV to smoke-test FP32 vs INT8"
    )
    parser.add_argument(
        "--keep-fp32", action="store_true",
        help="Keep the intermediate FP32 ONNX next to the quantized one",
    )
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    out_dir = Path(args.out_dir)
    if not model_dir.exists():
        print(f"model dir not found: {model_dir}", file=sys.stderr)
        return 2

    fp32_path = out_dir / "wav2vec2_fp32.onnx"
    int8_path = out_dir / "wav2vec2_int8.onnx"

    print(f"[export] exporting FP32 ONNX -> {fp32_path}")
    export_fp32_onnx(model_dir, fp32_path)

    print(f"[export] quantizing INT8 -> {int8_path}")
    quantize(fp32_path, int8_path)

    shutil.copyfile(args.labels_config, out_dir / "labels_config.json")
    thresholds_src = Path("thresholds.json")
    if thresholds_src.exists():
        shutil.copyfile(thresholds_src, out_dir / "thresholds.json")
    inference_meta = {
        "sample_rate": SAMPLE_RATE,
        "max_length": MAX_LENGTH,
        "input_name": "input_values",
        "output_name": "logits",
        "preprocessing": ["peak_normalize", "zero_mean_unit_var", "pad_or_truncate"],
    }
    with open(out_dir / "inference_meta.json", "w", encoding="utf-8") as f:
        json.dump(inference_meta, f, indent=2)

    sample = Path(args.sample) if args.sample else None
    smoke_test(model_dir, int8_path, sample)

    if not args.keep_fp32 and fp32_path.exists():
        fp32_path.unlink()

    int8_mb = int8_path.stat().st_size / (1024 * 1024)
    print(f"[done] wav2vec2_int8.onnx = {int8_mb:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
