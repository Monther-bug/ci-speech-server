"""
Wav2Vec2 binary pronunciation classifier — inference helpers.

Mirrors the preprocessing chain used in aimodel-2.py:
    1. librosa.load(sr=16000)        # resample to 16 kHz mono
    2. librosa.util.normalize(speech) # divide by max abs (peak normalize)
    3. feature_extractor(            # zero-mean unit-variance + pad/truncate
           padding="max_length",
           truncation=True,
           max_length=32000,
       )
"""

from __future__ import annotations

import io
import json
import os
from dataclasses import dataclass
from typing import Tuple

import librosa
import numpy as np
import torch
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification


SAMPLE_RATE = 16000
MAX_LENGTH = 32000  # 2 seconds at 16 kHz


@dataclass(frozen=True)
class Thresholds:
    excellent: float
    good_try: float

    def bucket(self, p_correct: float) -> str:
        if p_correct >= self.excellent:
            return "excellent"
        if p_correct >= self.good_try:
            return "good_try"
        return "retry"


@dataclass
class PredictionResult:
    p_correct: float
    p_incorrect: float
    level: str
    predicted_label: str


class PronunciationClassifier:
    def __init__(
        self,
        model_dir: str,
        labels_config_path: str,
        thresholds: Thresholds,
        device: str | None = None,
    ) -> None:
        with open(labels_config_path, "r", encoding="utf-8") as f:
            self.labels_config = json.load(f)
        self.id2label = {int(k): v for k, v in self.labels_config["id2label"].items()}
        if {0, 1} - set(self.id2label.keys()):
            raise ValueError(
                f"labels_config must define ids 0 and 1, got {self.id2label}"
            )

        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.feature_extractor = AutoFeatureExtractor.from_pretrained(model_dir)
        self.model = AutoModelForAudioClassification.from_pretrained(model_dir)
        self.model.to(self.device)
        self.model.eval()
        self.thresholds = thresholds

    def predict_from_wav_bytes(self, wav_bytes: bytes) -> PredictionResult:
        speech = self._load_wav_bytes(wav_bytes)
        return self.predict_from_samples(speech)

    def predict_from_samples(self, speech: np.ndarray) -> PredictionResult:
        speech = librosa.util.normalize(speech).astype(np.float32)
        inputs = self.feature_extractor(
            speech,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=MAX_LENGTH,
        )
        input_values = inputs.input_values.to(self.device)
        with torch.no_grad():
            logits = self.model(input_values=input_values).logits
        probs = torch.softmax(logits, dim=-1)[0].detach().cpu().numpy()
        p_incorrect = float(probs[0])
        p_correct = float(probs[1])
        predicted_id = int(np.argmax(probs))
        return PredictionResult(
            p_correct=p_correct,
            p_incorrect=p_incorrect,
            level=self.thresholds.bucket(p_correct),
            predicted_label=self.id2label[predicted_id],
        )

    @staticmethod
    def _load_wav_bytes(wav_bytes: bytes) -> np.ndarray:
        speech, _ = librosa.load(io.BytesIO(wav_bytes), sr=SAMPLE_RATE, mono=True)
        return speech.astype(np.float32)


def load_thresholds(path: str) -> Thresholds:
    if not os.path.exists(path):
        return Thresholds(excellent=0.80, good_try=0.50)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return Thresholds(
        excellent=float(data.get("excellent", 0.80)),
        good_try=float(data.get("good_try", 0.50)),
    )
