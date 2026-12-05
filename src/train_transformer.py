from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    get_linear_schedule_with_warmup,
)

from .common import (
    DEFAULT_MODEL,
    ROOT,
    fix_seed,
    json_serializable_default,
    load_wikiann,
    verified_wikiann_train_correction_count,
    write_results,
)
from .evaluation import evaluate_token_classifier


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(
    path: Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any,
    epoch: int,
    batch_in_epoch: int,
    global_step: int,
    epoch_loss: float,
    best_f1: float,
    best_epoch: int,
    config: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".tmp")
    trainable_parameters = {
        name: parameter.detach().cpu()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    torch.save(
        {
            "model": trainable_parameters,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "batch_in_epoch": batch_in_epoch,
            "global_step": global_step,
            "epoch_loss": epoch_loss,
            "best_f1": best_f1,
            "best_epoch": best_epoch,
            "config": config,
            "rng_state": capture_rng_state(),
        },
        temporary_path,
    )
    temporary_path.replace(path)


def latest_checkpoint(run_dir: Path) -> Path | None:
    checkpoints = list(run_dir.glob("checkpoint-*.pt"))
    if not checkpoints:
        return None
    return max(checkpoints, key=lambda path: int(path.stem.split("-")[-1]))


def latest_compatible_checkpoint(
    checkpoint_root: Path, compatible_hashes: set[str]
) -> Path | None:
    checkpoints = [
        checkpoint
        for config_hash in compatible_hashes
        for run_dir in checkpoint_root.glob(f"run-{config_hash}-*")
        if run_dir.is_dir()
        for checkpoint in run_dir.glob("checkpoint-*.pt")
    ]
    if not checkpoints:
        return None
    return max(
        checkpoints,
        key=lambda path: (
            int(path.stem.split("-")[-1]),
            path.stat().st_mtime,
        ),
    )


def format_duration(seconds: float) -> str:
    total_seconds = max(0, int(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds_part = divmod(remainder, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{seconds_part:02d}"
    return f"{minutes:02d}:{seconds_part:02d}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a transformer on WikiANN.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument(
        "--fine-tuning",
        choices=("lora", "full"),
        default="lora",
        help="Use LoRA adapters or fine-tune the complete model.",
    )
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=1,
        help="Accumulate gradients across this many batches before each optimizer update.",
    )
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.1)
    parser.add_argument(
        "--org-loss-weight",
        type=float,
        default=1.0,
        help="Loss multiplier for B-ORG and I-ORG; 1.0 disables weighting.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument(
        "--include-phoner-covid",
        action="store_true",
        help="Add PhoNER_COVID19 train data, projected to PER/ORG/LOC.",
    )
    parser.add_argument(
        "--apply-verified-corrections",
        action="store_true",
        help="Apply reviewed WikiANN train corrections; validation/test stay unchanged.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Prefer CUDA when available; automatically fall back to CPU otherwise.",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=500,
        help="Save a resumable checkpoint every N optimizer batches.",
    )
    parser.add_argument(
        "--resume",
        default="auto",
        help="Resume from the latest compatible checkpoint (auto), start fresh (none), or give a checkpoint path.",
    )
    parser.add_argument(
        "--no-promote",
        action="store_true",
        help="Save this experiment without replacing the selected best model.",
    )
    args = parser.parse_args()
    if (
        args.epochs < 1
        or args.batch_size < 1
        or args.gradient_accumulation_steps < 1
        or args.max_length < 8
        or args.lora_rank < 1
        or args.lora_alpha < 1
        or args.org_loss_weight <= 0
        or not 0 <= args.lora_dropout < 1
        or args.checkpoint_every < 1
    ):
        parser.error(
            "epochs, batch-size, gradient-accumulation-steps, checkpoint-every, "
            "and max-length must be positive and reasonable."
        )
    if (
        args.fine_tuning == "full"
        and args.device != "cpu"
        and torch.cuda.is_available()
        and torch.cuda.get_device_properties(0).total_memory < 16 * 1024**3
    ):
        raise RuntimeError(
            "Full fine-tuning is disabled on GPUs with less than 16 GiB VRAM. "
            "This machine's 4 GiB RTX 3050 is not sufficient for XLM-R full fine-tuning; "
            "use --fine-tuning lora or run full fine-tuning on a larger GPU/CPU."
        )

    fix_seed(args.seed)
    dataset, label_names = load_wikiann(
        include_phoner_covid=args.include_phoner_covid,
        apply_verified_corrections=args.apply_verified_corrections,
    )
    label_to_id = {label: index for index, label in enumerate(label_names)}
    id_to_label = {index: label for index, label in enumerate(label_names)}
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if not tokenizer.is_fast:
        raise RuntimeError("A fast tokenizer is required for word_ids label alignment.")

    def tokenize_batch(batch: dict[str, list]) -> dict[str, list]:
        encoded = tokenizer(
            batch["tokens"],
            is_split_into_words=True,
            truncation=True,
            max_length=args.max_length,
        )
        aligned_labels = []
        for batch_index, tags in enumerate(batch["ner_tags"]):
            word_ids = encoded.word_ids(batch_index=batch_index)
            previous_word_id = None
            sequence_labels = []
            for word_id in word_ids:
                if word_id is None:
                    sequence_labels.append(-100)
                elif word_id != previous_word_id:
                    sequence_labels.append(tags[word_id])
                else:
                    sequence_labels.append(-100)
                previous_word_id = word_id
            aligned_labels.append(sequence_labels)
        encoded["labels"] = aligned_labels
        return encoded

    encoded_dataset = dataset.map(
        tokenize_batch,
        batched=True,
        remove_columns=dataset["train"].column_names,
        desc="Tokenizing and aligning BIO labels",
    )
    if args.max_train_samples:
        encoded_dataset["train"] = encoded_dataset["train"].select(
            range(min(args.max_train_samples, len(encoded_dataset["train"])))
        )
    if args.max_eval_samples:
        for split_name in ("validation", "test"):
            encoded_dataset[split_name] = encoded_dataset[split_name].select(
                range(min(args.max_eval_samples, len(encoded_dataset[split_name])))
            )

    collator = DataCollatorForTokenClassification(tokenizer=tokenizer)
    validation_loader = DataLoader(
        encoded_dataset["validation"],
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collator,
    )
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but is unavailable in this Python environment. "
            "Install a CUDA-enabled PyTorch build and verify torch.cuda.is_available()."
        )
    if args.device == "cpu":
        device = torch.device("cpu")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
        print(
            "CUDA is not available in the active PyTorch environment; "
            "falling back to CPU. Install CUDA-enabled PyTorch to use the GPU.",
            flush=True,
        )

    if (
        args.fine_tuning == "full"
        and device.type == "cuda"
        and torch.cuda.get_device_properties(device).total_memory < 16 * 1024**3
    ):
        raise RuntimeError(
            "Full fine-tuning is disabled on GPUs with less than 16 GiB VRAM. "
            "This machine's 4 GiB RTX 3050 is not sufficient for XLM-R full fine-tuning; "
            "use --fine-tuning lora or run full fine-tuning on a larger GPU/CPU."
        )

    base_model = AutoModelForTokenClassification.from_pretrained(
        args.model,
        num_labels=len(label_names),
        id2label=id_to_label,
        label2id=label_to_id,
    )
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    if hasattr(base_model, "enable_input_require_grads"):
        base_model.enable_input_require_grads()
    if args.fine_tuning == "lora":
        model = get_peft_model(
            base_model,
            LoraConfig(
                task_type=TaskType.TOKEN_CLS,
                r=args.lora_rank,
                lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout,
                target_modules=["query", "value"],
                modules_to_save=["classifier"],
            ),
        )
        model.print_trainable_parameters()
    else:
        model = base_model
        trainable_count = sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        )
        total_count = sum(parameter.numel() for parameter in model.parameters())
        print(f"Full fine-tuning parameters: {trainable_count:,}/{total_count:,}")
    model.to(device)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.learning_rate,
    )
    use_cuda_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda_amp)
    micro_batches_per_epoch = (
        len(encoded_dataset["train"]) + args.batch_size - 1
    ) // args.batch_size
    steps_per_epoch = (
        micro_batches_per_epoch + args.gradient_accumulation_steps - 1
    ) // args.gradient_accumulation_steps
    total_steps = max(1, steps_per_epoch * args.epochs)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * 0.1),
        num_training_steps=total_steps,
    )

    config = {
        "model": args.model,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "effective_batch_size": (
            args.batch_size * args.gradient_accumulation_steps
        ),
        "learning_rate": args.learning_rate,
        "max_length": args.max_length,
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "fine_tuning": args.fine_tuning,
        "org_loss_weight": args.org_loss_weight,
        "gradient_checkpointing": True,
        "seed": args.seed,
        "max_train_samples": args.max_train_samples,
        "max_eval_samples": args.max_eval_samples,
        "include_phoner_covid": args.include_phoner_covid,
        "apply_verified_corrections": args.apply_verified_corrections,
        "verified_train_correction_count": (
            verified_wikiann_train_correction_count()
            if args.apply_verified_corrections
            else 0
        ),
        "decoder": "iob2-viterbi-v1",
        "train_sentences": len(encoded_dataset["train"]),
        "validation_sentences": len(encoded_dataset["validation"]),
        "labels": label_names,
    }
    def hash_config(value: dict[str, Any]) -> str:
        return hashlib.sha256(
            json.dumps(value, sort_keys=True).encode("utf-8")
        ).hexdigest()[:12]

    config_hash = hash_config(config)
    legacy_config = {
        key: value
        for key, value in config.items()
        if key
        not in {
            "fine_tuning",
            "org_loss_weight",
            "apply_verified_corrections",
            "verified_train_correction_count",
        }
    }
    previous_config = {
        key: value
        for key, value in config.items()
        if key not in {"apply_verified_corrections", "verified_train_correction_count"}
    }
    compatible_hashes = {
        config_hash,
        hash_config(previous_config),
        hash_config(legacy_config),
    }
    checkpoint_root = ROOT / "models" / "xlmr_checkpoints"

    resume_path: Path | None = None
    if args.resume == "auto":
        resume_path = latest_compatible_checkpoint(
            checkpoint_root, compatible_hashes
        )
    elif args.resume != "none":
        resume_path = Path(args.resume).expanduser().resolve()
        if not resume_path.is_file():
            parser.error(f"Checkpoint file does not exist: {resume_path}")

    if resume_path is not None:
        run_dir = resume_path.parent
    else:
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        run_dir = checkpoint_root / f"run-{config_hash}-{run_id}"

    model_path = ROOT / "models" / "xlmr_lora_runs" / config_hash
    best_f1 = -1.0
    best_epoch = 0
    start_epoch = 0
    start_batch = 0
    epoch_loss = 0.0
    global_step = 0
    rng_state_to_restore: dict[str, Any] | None = None

    if resume_path is not None:
        checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
        saved_config = checkpoint.get("config", {})
        missing_defaults = {
            "fine_tuning": "lora",
            "org_loss_weight": 1.0,
            "apply_verified_corrections": False,
            "verified_train_correction_count": 0,
        }
        config_matches = all(
            saved_config.get(key, missing_defaults.get(key)) == value
            for key, value in config.items()
        ) and set(saved_config).issubset(config)
        if not config_matches:
            print("\n========== CHECKPOINT CONFIG DIFFERENCES ==========")

            all_keys = sorted(set(saved_config) | set(config))

            for key in all_keys:
                old_value = saved_config.get(key, "<MISSING>")
                new_value = config.get(key, "<MISSING>")

                if old_value != new_value:
                    print(f"{key}:")
                    print(f"  Checkpoint: {old_value}")
                    print(f"  Current:    {new_value}")

            print("\nCheckpoint keys:", sorted(saved_config.keys()))
            print("Current keys:", sorted(config.keys()))

            parser.error(
                "Checkpoint settings do not match this run. "
                "See differences above."
            )
        trainable_names = {
            name for name, parameter in model.named_parameters() if parameter.requires_grad
        }
        saved_names = set(checkpoint["model"])
        if saved_names != trainable_names:
            parser.error(
                "Checkpoint LoRA parameter set does not match this run. "
                "Use --resume none to start a new run."
            )
        model.load_state_dict(checkpoint["model"], strict=False)
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler_state = checkpoint.get("scaler", {})
        if scaler_state:
            scaler.load_state_dict(scaler_state)
        start_epoch = int(checkpoint["epoch"])
        start_batch = int(checkpoint["batch_in_epoch"])
        global_step = int(checkpoint["global_step"])
        epoch_loss = float(checkpoint["epoch_loss"])
        best_f1 = float(checkpoint["best_f1"])
        best_epoch = int(checkpoint["best_epoch"])
        rng_state_to_restore = checkpoint["rng_state"]
        print(
            f"Resuming {resume_path} at epoch {start_epoch + 1}, "
            f"batch {start_batch + 1}, global batch {global_step}."
        )
    else:
        print(f"Starting a new run; checkpoints will be saved in {run_dir}")

    print(
        f"Training on {device}; train sentences: {len(encoded_dataset['train'])}; "
        f"effective batch size: "
        f"{args.batch_size * args.gradient_accumulation_steps}"
    )
    run_started_at = time.monotonic()
    run_start_step = global_step
    completed = False
    epoch_index = start_epoch
    completed_batches = start_batch
    accumulation_start_batch = start_batch
    accumulation_start_rng: dict[str, Any] | None = None
    accumulation_start_loss = epoch_loss
    accumulation_count = 0
    history_path = run_dir / "validation_history.jsonl"
    if history_path.is_file():
        validation_history = [
            json.loads(line)
            for line in history_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        validation_history = []
    best_validation_report = next(
        (
            entry["entity_report"]
            for entry in validation_history
            if entry["epoch"] == best_epoch and "entity_report" in entry
        ),
        {},
    )
    try:
        for epoch_index in range(start_epoch, args.epochs):
            completed_batches = start_batch
            accumulation_start_batch = start_batch
            accumulation_start_rng = None
            accumulation_start_loss = epoch_loss
            accumulation_count = 0
            epoch_generator = torch.Generator()
            epoch_generator.manual_seed(args.seed + epoch_index)
            permutation = torch.randperm(
                len(encoded_dataset["train"]), generator=epoch_generator
            ).tolist()
            epoch_dataset = Subset(encoded_dataset["train"], permutation)
            train_loader = DataLoader(
                epoch_dataset,
                batch_size=args.batch_size,
                shuffle=False,
                collate_fn=collator,
            )
            train_iterator = iter(train_loader)

            if rng_state_to_restore is not None:
                restore_rng_state(rng_state_to_restore)
                rng_state_to_restore = None
            for _ in range(start_batch):
                next(train_iterator)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            for batch_index in range(start_batch, len(train_loader)):
                if accumulation_count == 0:
                    accumulation_start_batch = batch_index
                    accumulation_start_loss = epoch_loss
                    accumulation_start_rng = capture_rng_state()
                batch = next(train_iterator)
                batch = {key: value.to(device) for key, value in batch.items()}
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=use_cuda_amp,
                ):
                    outputs = model(**batch)
                    if args.org_loss_weight == 1.0:
                        loss = outputs.loss
                    else:
                        class_weights = torch.ones(
                            len(label_names), device=device, dtype=torch.float32
                        )
                        for label_id, label_name in enumerate(label_names):
                            if label_name.endswith("-ORG"):
                                class_weights[label_id] = args.org_loss_weight
                        loss = F.cross_entropy(
                            outputs.logits.float().reshape(-1, len(label_names)),
                            batch["labels"].reshape(-1),
                            weight=class_weights,
                            ignore_index=-100,
                        )
                scaler.scale(
                    loss / args.gradient_accumulation_steps
                ).backward()
                accumulation_count += 1
                loss_value = float(loss.detach().cpu())
                epoch_loss += loss_value
                completed_batches = batch_index + 1
                is_update_step = (
                    accumulation_count == args.gradient_accumulation_steps
                    or completed_batches == len(train_loader)
                )
                if is_update_step:
                    scaler.unscale_(optimizer)
                    if accumulation_count < args.gradient_accumulation_steps:
                        correction = (
                            args.gradient_accumulation_steps / accumulation_count
                        )
                        for parameter in model.parameters():
                            if parameter.grad is not None:
                                parameter.grad.mul_(correction)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    previous_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() >= previous_scale:
                        scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    accumulation_count = 0
                    accumulation_start_rng = None
                    global_step += 1

                if is_update_step and global_step % args.checkpoint_every == 0:
                    checkpoint_path = run_dir / f"checkpoint-{global_step:08d}.pt"
                    save_checkpoint(
                        checkpoint_path,
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        scaler=scaler,
                        epoch=epoch_index,
                        batch_in_epoch=completed_batches,
                        global_step=global_step,
                        epoch_loss=epoch_loss,
                        best_f1=best_f1,
                        best_epoch=best_epoch,
                        config=config,
                    )
                    sys.stdout.write("\n")
                    print(
                        f"Saved checkpoint at global batch {global_step}: "
                        f"{checkpoint_path}"
                    )

                elapsed = time.monotonic() - run_started_at
                processed_this_run = global_step - run_start_step
                batches_per_second = (
                    processed_this_run / elapsed if elapsed > 0 else 0.0
                )
                remaining_batches = max(0, total_steps - global_step)
                eta = (
                    remaining_batches / batches_per_second
                    if batches_per_second > 0
                    else 0.0
                )
                progress = min(100.0, 100.0 * global_step / total_steps)
                status = (
                    f"Epoch {epoch_index + 1}/{args.epochs} | "
                    f"{completed_batches}/{len(train_loader)} batch | "
                    f"{global_step}/{total_steps} total ({progress:5.1f}%) | "
                    f"elapsed {format_duration(elapsed)} | "
                    f"ETA {format_duration(eta)} | "
                    f"loss {loss_value:.4f} | "
                    f"{batches_per_second:.2f} batch/s"
                )
                sys.stdout.write(f"\r{status:<140}")
                sys.stdout.flush()

            sys.stdout.write("\n")
            validation_result = evaluate_token_classifier(
                model, validation_loader, device, label_names, use_cuda_amp
            )
            raw_metrics = validation_result["raw_argmax"]
            constrained_metrics = validation_result["bio_constrained"]
            validation_history.append(
                {
                    "epoch": epoch_index + 1,
                    "raw_argmax": raw_metrics,
                    "bio_constrained": constrained_metrics,
                    "entity_report": validation_result["constrained_report"],
                }
            )
            history_path.parent.mkdir(parents=True, exist_ok=True)
            with history_path.open("a", encoding="utf-8") as history_file:
                history_file.write(
                    json.dumps(
                        validation_history[-1],
                        ensure_ascii=False,
                        default=json_serializable_default,
                    )
                    + "\n"
                )
            mean_loss = epoch_loss / max(1, completed_batches)
            print(
                f"Epoch {epoch_index + 1}/{args.epochs} complete; "
                f"mean_loss={mean_loss:.4f}, "
                f"validation raw F1={raw_metrics['f1']:.4f}, "
                f"BIO-constrained Precision={constrained_metrics['precision']:.4f}, "
                f"Recall={constrained_metrics['recall']:.4f}, "
                f"F1={constrained_metrics['f1']:.4f}",
                flush=True,
            )
            if constrained_metrics["f1"] > best_f1:
                best_f1 = constrained_metrics["f1"]
                best_epoch = epoch_index + 1
                best_validation_report = validation_result["constrained_report"]
                model_path.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(model_path)
                tokenizer.save_pretrained(model_path)
                (model_path / "labels.json").write_text(
                    json.dumps(label_names, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                (model_path / "base_model.json").write_text(
                    json.dumps({"model": args.model}, indent=2) + "\n",
                    encoding="utf-8",
                )
                write_results(
                    model_path / "training_config.json",
                    {
                        **config,
                        "best_epoch": best_epoch,
                        "validation_raw_argmax": raw_metrics,
                        "validation_bio_constrained": constrained_metrics,
                        "validation_entity_report": best_validation_report,
                    },
                )

            epoch_loss = 0.0
            start_batch = 0
            boundary_checkpoint = run_dir / f"checkpoint-{global_step:08d}.pt"
            save_checkpoint(
                boundary_checkpoint,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=epoch_index + 1,
                batch_in_epoch=0,
                global_step=global_step,
                epoch_loss=epoch_loss,
                best_f1=best_f1,
                best_epoch=best_epoch,
                config=config,
            )
        completed = True
    except KeyboardInterrupt:
        if accumulation_count:
            optimizer.zero_grad(set_to_none=True)
            epoch_loss = accumulation_start_loss
            completed_batches = accumulation_start_batch
            if accumulation_start_rng is not None:
                restore_rng_state(accumulation_start_rng)
        checkpoint_path = run_dir / f"checkpoint-{global_step:08d}.pt"
        save_checkpoint(
            checkpoint_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            epoch=epoch_index,
            batch_in_epoch=completed_batches,
            global_step=global_step,
            epoch_loss=epoch_loss,
            best_f1=best_f1,
            best_epoch=best_epoch,
            config=config,
        )
        print(
            f"\nTraining interrupted. Saved latest checkpoint: {checkpoint_path}\n"
            "Run the same command again to resume automatically.",
            flush=True,
        )

    if not completed:
        return
    if not model_path.is_dir():
        raise RuntimeError(
            "Training finished without a best model checkpoint. "
            "Check that validation contains labeled entities."
        )
    result = {
        "model": args.model,
        "dataset": "unimelb-nlp/wikiann",
        "config": "vi",
        "training_data_sources": (
            ["WikiANN vi train", "PhoNER_COVID19 train (PER/ORG/LOC projection)"]
            if args.include_phoner_covid
            else ["WikiANN vi train"]
        ),
        "verified_train_corrections": (
            verified_wikiann_train_correction_count()
            if args.apply_verified_corrections
            else 0
        ),
        "seed": args.seed,
        "best_epoch": best_epoch,
        "validation_best_f1": best_f1,
        "best_validation_raw_argmax": next(
            (
                entry["raw_argmax"]
                for entry in validation_history
                if entry["epoch"] == best_epoch
            ),
            {},
        ),
        "best_validation_bio_constrained": next(
            (
                entry["bio_constrained"]
                for entry in validation_history
                if entry["epoch"] == best_epoch
            ),
            {},
        ),
        "best_validation_entity_report": best_validation_report,
        "validation_history": validation_history,
        "train_sentences": len(encoded_dataset["train"]),
        "validation_sentences": len(encoded_dataset["validation"]),
        "selection_metric": "strict entity-level F1 with IOB2-constrained decoding",
        "max_length": args.max_length,
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "effective_batch_size": (
            args.batch_size * args.gradient_accumulation_steps
        ),
        "learning_rate": args.learning_rate,
        "device": str(device),
        "fine_tuning": args.fine_tuning,
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "org_loss_weight": args.org_loss_weight,
        "adapter_path": str(model_path),
    }
    result_path = ROOT / "results" / f"xlmr_validation_{config_hash}.json"
    write_results(result_path, result)
    selected_dir = ROOT / "models" / "xlmr_lora"
    selection_file = selected_dir / "selection.json"
    previous_f1 = -1.0
    if selection_file.is_file():
        previous_selection = json.loads(selection_file.read_text(encoding="utf-8"))
        previous_f1 = float(previous_selection.get("validation_f1", -1.0))
    else:
        previous_result_path = ROOT / "results" / "xlmr_validation_decode.json"
        if previous_result_path.is_file():
            previous_result = json.loads(
                previous_result_path.read_text(encoding="utf-8")
            )
            previous_f1 = float(
                previous_result.get("bio_constrained", {}).get("f1", -1.0)
            )
    if args.no_promote:
        print(
            "Promotion disabled; selected model remains unchanged:",
            selected_dir,
        )
    elif best_f1 > previous_f1:
        shutil.copytree(model_path, selected_dir, dirs_exist_ok=True)
        selection_file.write_text(
            json.dumps(
                {
                    "adapter_path": str(model_path),
                    "validation_f1": best_f1,
                    "best_epoch": best_epoch,
                    "config_hash": config_hash,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"Selected as current best validation model: {selected_dir}")
    print(f"Best validation BIO-constrained F1: {best_f1:.4f}")
    print("Test set was not evaluated; use: python -m src.evaluate_transformer")
    print("Saved adapter:", model_path)
    print("Saved validation results:", result_path)


if __name__ == "__main__":
    main()
