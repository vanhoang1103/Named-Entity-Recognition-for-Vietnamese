from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import joblib
import torch
from peft import PeftModel
from transformers import AutoModelForTokenClassification, AutoTokenizer

from .common import ROOT
from .decoding import bio_constrained_decode
from .train_crf import sentence_features


def bio_to_spans(tokens: list[str], tags: list[str]) -> list[dict[str, Any]]:
    spans: list[dict[str, Any]] = []
    start = None
    entity_type = None
    for index in range(len(tokens) + 1):
        tag = tags[index] if index < len(tags) else "O"
        prefix, _, tag_type = tag.partition("-")
        continues = prefix == "I" and tag_type == entity_type and start is not None
        begins = prefix == "B" or (prefix == "I" and not continues)
        if start is not None and not continues:
            spans.append(
                {
                    "start": start,
                    "end": index,
                    "text": " ".join(tokens[start:index]),
                    "type": entity_type,
                }
            )
            start = None
            entity_type = None
        if begins:
            start = index
            entity_type = tag_type
    return spans


def _crf_predict(tokens: list[str]) -> list[str]:
    model_file = ROOT / "models" / "crf.joblib"
    if not model_file.exists():
        raise FileNotFoundError("CRF is not trained. Run: python -m src.train_crf")
    payload = joblib.load(model_file)
    return payload["model"].predict_single(sentence_features(tokens))


def _transformer_predict(tokens: list[str]) -> list[str]:
    model_dir = ROOT / "models" / "xlmr_lora"
    if not model_dir.exists():
        raise FileNotFoundError(
            "XLM-R LoRA is not trained. Run: python -m src.train_transformer"
        )
    labels_path = model_dir / "labels.json"
    if not labels_path.is_file():
        raise FileNotFoundError(
            f"Missing label metadata at {labels_path}. Train the LoRA model first."
        )
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    base_model_path = model_dir / "base_model.json"
    base_model_name = (
        json.loads(base_model_path.read_text(encoding="utf-8"))["model"]
        if base_model_path.is_file()
        else "xlm-roberta-base"
    )
    training_config_path = model_dir / "training_config.json"
    training_config = (
        json.loads(training_config_path.read_text(encoding="utf-8"))
        if training_config_path.is_file()
        else {}
    )
    label_to_id = {label: index for index, label in enumerate(labels)}
    id_to_label = {index: label for index, label in enumerate(labels)}
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    if training_config.get("fine_tuning", "lora").lower() == "full":
        model = AutoModelForTokenClassification.from_pretrained(model_dir)
    else:
        base_model = AutoModelForTokenClassification.from_pretrained(
            base_model_name,
            num_labels=len(labels),
            id2label=id_to_label,
            label2id=label_to_id,
        )
        model = PeftModel.from_pretrained(base_model, model_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    encoded = tokenizer(
        tokens,
        is_split_into_words=True,
        truncation=True,
        max_length=int(training_config.get("max_length", 128)),
        return_tensors="pt",
    )
    word_ids = encoded.word_ids(batch_index=0)
    with torch.no_grad():
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=device.type == "cuda",
        ):
            logits = model(
                **{key: value.to(device) for key, value in encoded.items()}
            ).logits
    token_logits = logits[0].float().cpu().numpy()
    word_logits: list[list[float]] = []
    previous_word_id = None
    for word_id, token_logit in zip(word_ids, token_logits):
        if word_id is not None and word_id != previous_word_id:
            word_logits.append(token_logit)
        previous_word_id = word_id
    predictions = bio_constrained_decode(word_logits, labels)
    return predictions[: len(tokens)]


def predict_text(text: str, model_name: str = "XLM-RoBERTa") -> tuple[list[str], list[dict[str, Any]]]:
    tokens = re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)
    if not tokens:
        return tokens, []
    tags = _crf_predict(tokens) if model_name == "CRF" else _transformer_predict(tokens)
    return tokens, bio_to_spans(tokens, tags)
