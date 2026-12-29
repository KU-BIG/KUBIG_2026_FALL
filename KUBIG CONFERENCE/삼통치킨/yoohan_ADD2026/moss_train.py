#!/usr/bin/env python3
"""Add resume, LoRA-gradient checks, and profiling to the official trainer."""

import argparse
import atexit
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path
from types import MethodType

os.environ.setdefault("USE_TF", "0")


FIXED_BATCH_KEYS = (
    "input_ids",
    "labels",
    "attention_mask",
    "audio_input_mask",
)


def downsampled_audio_tokens(frame_count):
    for _ in range(3):
        frame_count = (frame_count - 1) // 2 + 1
    return frame_count


class MossAudioDataCollator:
    """Trim text padding and right-pad mel features without reordering."""

    def __init__(self):
        self.reported = False

    def __call__(self, features):
        import torch

        if not features:
            raise ValueError("Cannot collate an empty MOSS-Audio batch")

        required = {*FIXED_BATCH_KEYS, "audio_data", "audio_data_seqlens"}
        for index, feature in enumerate(features):
            missing = required.difference(feature)
            if missing:
                raise KeyError(
                    f"MOSS-Audio sample {index} is missing keys: {sorted(missing)}"
                )

        sequence_width = int(features[0]["attention_mask"].shape[-1])
        valid_sequence_lengths = []
        for index, feature in enumerate(features):
            attention_values = [
                int(value) for value in feature["attention_mask"].tolist()
            ]
            valid_length = sum(attention_values)
            if valid_length <= 0 or attention_values != (
                [1] * valid_length + [0] * (sequence_width - valid_length)
            ):
                raise RuntimeError(
                    f"attention_mask for sample {index} is not right padded"
                )
            if any(
                int(value) != -100
                for value in feature["labels"][valid_length:].tolist()
            ):
                raise RuntimeError(
                    f"Refusing to trim supervised labels from sample {index}"
                )
            if any(feature["audio_input_mask"][valid_length:].tolist()):
                raise RuntimeError(
                    f"Refusing to trim audio tokens from sample {index}"
                )
            valid_sequence_lengths.append(valid_length)
        trimmed_sequence_length = max(valid_sequence_lengths)

        batch = {}
        for key in FIXED_BATCH_KEYS:
            reference_shape = tuple(features[0][key].shape)
            for index, feature in enumerate(features[1:], start=1):
                shape = tuple(feature[key].shape)
                if shape != reference_shape:
                    raise RuntimeError(
                        f"Cannot stack {key}: sample 0 has {reference_shape}, "
                        f"sample {index} has {shape}"
                    )
            batch[key] = torch.stack(
                [feature[key] for feature in features]
            )[:, :trimmed_sequence_length]

        audio_features = [feature["audio_data"] for feature in features]
        reference_mels = int(audio_features[0].shape[0])
        reference_dtype = audio_features[0].dtype
        frame_lengths = []
        for index, (audio, feature) in enumerate(zip(audio_features, features)):
            if audio.ndim != 2:
                raise RuntimeError(
                    f"audio_data for sample {index} must be [n_mels, T], "
                    f"got {tuple(audio.shape)}"
                )
            if int(audio.shape[0]) != reference_mels:
                raise RuntimeError(
                    f"audio_data mel bins differ: expected {reference_mels}, "
                    f"got {int(audio.shape[0])} for sample {index}"
                )
            if audio.dtype != reference_dtype:
                raise RuntimeError(
                    f"audio_data dtype differs for sample {index}: "
                    f"expected {reference_dtype}, got {audio.dtype}"
                )
            declared_length = int(feature["audio_data_seqlens"].item())
            actual_length = int(audio.shape[-1])
            if declared_length != actual_length or declared_length <= 0:
                raise RuntimeError(
                    f"audio_data_seqlens mismatch for sample {index}: "
                    f"declared={declared_length}, actual={actual_length}"
                )
            frame_lengths.append(declared_length)

        max_frames = max(frame_lengths)
        padded_audio = audio_features[0].new_zeros(
            (len(features), reference_mels, max_frames)
        )
        for index, (audio, frame_length) in enumerate(
            zip(audio_features, frame_lengths)
        ):
            padded_audio[index, :, :frame_length].copy_(audio)

        expected_audio_tokens = [
            downsampled_audio_tokens(frame_length)
            for frame_length in frame_lengths
        ]
        mask_audio_tokens = [
            int(value)
            for value in batch["audio_input_mask"].sum(dim=1).tolist()
        ]
        if mask_audio_tokens != expected_audio_tokens:
            raise RuntimeError(
                "DeepStack audio-token alignment failed: "
                f"mask={mask_audio_tokens}, encoded={expected_audio_tokens}"
            )

        batch["audio_data"] = padded_audio
        batch["audio_data_seqlens"] = torch.tensor(
            frame_lengths, dtype=torch.long
        )
        if not self.reported:
            print(
                "[collator] validated dynamic batch: "
                f"batch={len(features)}, frames={frame_lengths}, "
                f"padded_to={max_frames}, audio_tokens={expected_audio_tokens}, "
                f"sequence_lengths={valid_sequence_lengths}, "
                f"trimmed={sequence_width}->{trimmed_sequence_length}"
            )
            self.reported = True
        return batch


def parse_wrapper_args():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--moss-repo", type=Path, required=True)
    parser.add_argument("--profile-json", type=Path, required=True)
    parser.add_argument("--resume-from-checkpoint")
    parser.add_argument("--require-lora-gradient", action="store_true")
    parser.add_argument("--samplewise-audio-encoder", action="store_true")
    wrapper, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0], *remaining]
    return wrapper, remaining


def argument_value(arguments, name, default=None):
    try:
        return arguments[arguments.index(name) + 1]
    except (ValueError, IndexError):
        return default


def latest_checkpoint(output_dir):
    checkpoints = []
    for path in output_dir.glob("checkpoint-*"):
        if not path.is_dir() or not (path / "trainer_state.json").is_file():
            continue
        try:
            step = int(path.name.rsplit("-", 1)[1])
        except ValueError:
            continue
        checkpoints.append((step, path))
    return max(checkpoints, default=(None, None))[1]


def load_registered_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def directory_size(path, recursive=True):
    if not path.is_dir():
        return 0
    files = path.rglob("*") if recursive else path.glob("*")
    return sum(item.stat().st_size for item in files if item.is_file())


def resolve_moss_model(model):
    get_base_model = getattr(model, "get_base_model", None)
    moss_model = get_base_model() if callable(get_base_model) else model
    if not hasattr(moss_model, "language_model"):
        raise RuntimeError(
            "Could not resolve MossAudioModel from the training model"
        )
    return moss_model


def install_samplewise_audio_encoder(moss_model):
    """Preserve batch-size-1 audio features while batching the language model."""
    if getattr(moss_model, "_samplewise_audio_encoder_enabled", False):
        return

    import torch

    original_get_audio_features = moss_model.get_audio_features

    def samplewise_get_audio_features(self, input_features, feature_lens):
        if input_features.dim() != 3 or int(input_features.shape[0]) <= 1:
            return original_get_audio_features(input_features, feature_lens)

        if feature_lens is None:
            lengths = [int(input_features.shape[-1])] * int(input_features.shape[0])
        else:
            lengths = [int(value) for value in feature_lens.tolist()]
        if len(lengths) != int(input_features.shape[0]):
            raise RuntimeError(
                "Audio batch and feature-length counts differ: "
                f"batch={int(input_features.shape[0])}, lengths={len(lengths)}"
            )

        audio_parts = []
        deepstack_parts = None
        for index, frame_length in enumerate(lengths):
            audio, deepstack = original_get_audio_features(
                input_features[index, :, :frame_length],
                torch.tensor(
                    [frame_length],
                    device=input_features.device,
                    dtype=torch.long,
                ),
            )
            audio_parts.append(audio)
            if deepstack_parts is None:
                deepstack_parts = [[] for _ in range(len(deepstack or ()))]
            if len(deepstack or ()) != len(deepstack_parts):
                raise RuntimeError(
                    "DeepStack output count differs between audio samples"
                )
            for layer_index, hidden in enumerate(deepstack or ()):
                deepstack_parts[layer_index].append(hidden)

        audio = torch.cat(audio_parts, dim=1)
        deepstack = [torch.cat(parts, dim=1) for parts in (deepstack_parts or [])]
        return audio, deepstack

    moss_model.get_audio_features = MethodType(
        samplewise_get_audio_features, moss_model
    )
    moss_model._samplewise_audio_encoder_enabled = True
    print(
        "[audio-batching] sample-wise audio encoder enabled; "
        "language-model batching remains enabled"
    )


def disable_training_cache(moss_model):
    configs = (
        ("model.config", getattr(moss_model, "config", None)),
        (
            "model.config.language_config",
            getattr(getattr(moss_model, "config", None), "language_config", None),
        ),
        (
            "model.language_model.config",
            getattr(getattr(moss_model, "language_model", None), "config", None),
        ),
    )
    disabled = []
    for name, config in configs:
        if config is not None and hasattr(config, "use_cache"):
            config.use_cache = False
            disabled.append(name)
    if not disabled:
        raise RuntimeError("No MOSS/Qwen cache configuration was found")
    if any(
        getattr(config, "use_cache", None) is not False
        for _, config in configs
        if config is not None and hasattr(config, "use_cache")
    ):
        raise RuntimeError("Failed to disable use_cache for MOSS training")
    return disabled


def install_safe_gradient_checkpointing(model, captured):
    original_enable = getattr(model, "gradient_checkpointing_enable", None)
    if not callable(original_enable):
        raise RuntimeError("Training model does not support gradient checkpointing")

    moss_model = resolve_moss_model(model)
    language_model = moss_model.language_model
    layers = list(getattr(language_model, "layers", ()))
    deepstack_mergers = list(
        getattr(moss_model, "deepstack_audio_merger_list", ())
    )
    hooked_layer_count = len(deepstack_mergers)
    if not layers:
        raise RuntimeError("MOSS language model has no decoder layers")
    if hooked_layer_count > len(layers):
        raise RuntimeError(
            "DeepStack hook count exceeds the number of language-model layers"
        )

    def safe_enable(gradient_checkpointing_kwargs=None):
        checkpointing_kwargs = dict(gradient_checkpointing_kwargs or {})
        checkpointing_kwargs["use_reentrant"] = False
        disabled_cache_configs = disable_training_cache(moss_model)
        original_enable(
            gradient_checkpointing_kwargs=checkpointing_kwargs
        )

        enable_input_grads = getattr(model, "enable_input_require_grads", None)
        if not callable(enable_input_grads):
            raise RuntimeError(
                "LoRA gradient checkpointing requires input gradients"
            )
        enable_input_grads()

        for layer_index, layer in enumerate(layers):
            if not hasattr(layer, "gradient_checkpointing"):
                raise RuntimeError(
                    f"Language-model layer {layer_index} has no "
                    "gradient_checkpointing flag"
                )
            if layer_index < hooked_layer_count:
                layer.gradient_checkpointing = False

        skipped_layers = [
            index
            for index, layer in enumerate(layers)
            if not layer.gradient_checkpointing
        ]
        checkpointed_layers = [
            index
            for index, layer in enumerate(layers)
            if layer.gradient_checkpointing
        ]
        expected_skipped = list(range(hooked_layer_count))
        expected_checkpointed = list(range(hooked_layer_count, len(layers)))
        if skipped_layers != expected_skipped:
            raise RuntimeError(
                "Unexpected non-checkpointed language-model layers: "
                f"{skipped_layers}; expected {expected_skipped}"
            )
        if checkpointed_layers != expected_checkpointed:
            raise RuntimeError(
                "Unexpected checkpointed language-model layers: "
                f"{checkpointed_layers}; expected {expected_checkpointed}"
            )

        captured["gradient_checkpointing"] = True
        captured["gradient_checkpointing_kwargs"] = checkpointing_kwargs
        captured["input_require_grads_enabled"] = True
        captured["deepstack_non_checkpointed_layers"] = skipped_layers
        captured["checkpointed_language_layers"] = checkpointed_layers
        captured["cache_disabled_configs"] = disabled_cache_configs
        print(
            "[gradient-checkpointing] "
            f"DeepStack layers {skipped_layers} excluded; "
            f"checkpointed layers={len(checkpointed_layers)}/{len(layers)}; "
            f"kwargs={checkpointing_kwargs}; use_cache=False"
        )

    model.gradient_checkpointing_enable = safe_enable


def validate_dynamic_padding(trainer):
    import torch

    feature = trainer.train_dataset[0]
    trimmed_batch = trainer.data_collator([feature])
    padded_batch = {
        key: feature[key].unsqueeze(0)
        for key in FIXED_BATCH_KEYS
    }
    padded_batch["audio_data"] = feature["audio_data"].unsqueeze(0)
    padded_batch["audio_data_seqlens"] = feature[
        "audio_data_seqlens"
    ].reshape(1)

    padded_length = int(padded_batch["input_ids"].shape[-1])
    trimmed_length = int(trimmed_batch["input_ids"].shape[-1])
    if trimmed_length >= padded_length:
        raise RuntimeError(
            "Dynamic padding did not shorten the validation sequence: "
            f"{padded_length}->{trimmed_length}"
        )

    model = trainer.model
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()

    def forward_loss(batch):
        inputs = {
            key: value.to(device)
            for key, value in batch.items()
        }
        inputs["use_cache"] = False
        output = model(**inputs)
        loss = float(output.loss.detach().float().item())
        del output
        return loss

    try:
        with torch.no_grad():
            padded_loss = forward_loss(padded_batch)
            torch.cuda.empty_cache()
            trimmed_loss = forward_loss(trimmed_batch)
    finally:
        if was_training:
            model.train()
        torch.cuda.empty_cache()

    if not math.isfinite(padded_loss) or not math.isfinite(trimmed_loss):
        raise RuntimeError(
            f"Non-finite dynamic-padding loss: "
            f"padded={padded_loss}, trimmed={trimmed_loss}"
        )
    absolute_difference = abs(trimmed_loss - padded_loss)
    relative_difference = absolute_difference / max(abs(padded_loss), 1e-12)
    if relative_difference > 0.01:
        raise RuntimeError(
            "Dynamic-padding loss equivalence failed: "
            f"padded={padded_loss:.6f}, trimmed={trimmed_loss:.6f}, "
            f"relative_diff={relative_difference:.6f}"
        )

    result = {
        "performed": True,
        "padded_length": padded_length,
        "trimmed_length": trimmed_length,
        "padded_loss": padded_loss,
        "trimmed_loss": trimmed_loss,
        "absolute_loss_difference": absolute_difference,
        "relative_loss_difference": relative_difference,
    }
    print(f"[dynamic-padding-check] {json.dumps(result)}")
    return result


def validate_deepstack_batch(trainer):
    import torch

    batch_size = int(trainer.args.per_device_train_batch_size)
    if batch_size <= 1:
        return {"performed": False, "reason": "batch_size=1"}
    if len(trainer.train_dataset) < batch_size:
        raise RuntimeError(
            f"Training dataset has fewer rows than batch size {batch_size}"
        )

    features = [trainer.train_dataset[index] for index in range(batch_size)]
    frame_lengths = [int(feature["audio_data"].shape[-1]) for feature in features]
    if len(set(frame_lengths)) == 1:
        for index in range(batch_size, min(len(trainer.train_dataset), 32)):
            candidate = trainer.train_dataset[index]
            if int(candidate["audio_data"].shape[-1]) != frame_lengths[0]:
                features[-1] = candidate
                break
    batch = trainer.data_collator(features)
    moss_model = resolve_moss_model(trainer.model)
    device = next(moss_model.parameters()).device
    was_training = moss_model.training
    moss_model.eval()
    try:
        with torch.no_grad():
            batch_audio, batch_deepstack = moss_model.get_audio_features(
                batch["audio_data"].to(device),
                batch["audio_data_seqlens"].to(device),
            )
            single_audio_parts = []
            single_deepstack_parts = None
            for index, frame_length in enumerate(
                batch["audio_data_seqlens"].tolist()
            ):
                single_audio, single_deepstack = moss_model.get_audio_features(
                    batch["audio_data"][index, :, :frame_length].to(device),
                    torch.tensor([frame_length], device=device),
                )
                single_audio_parts.append(single_audio)
                if single_deepstack_parts is None:
                    single_deepstack_parts = [
                        [] for _ in range(len(single_deepstack or ()))
                    ]
                if len(single_deepstack or ()) != len(single_deepstack_parts):
                    raise RuntimeError(
                        "DeepStack output count differs between samples"
                    )
                for layer_index, hidden in enumerate(single_deepstack or ()):
                    single_deepstack_parts[layer_index].append(hidden)

            expected_audio = torch.cat(single_audio_parts, dim=1)
            expected_deepstack = [
                torch.cat(parts, dim=1)
                for parts in (single_deepstack_parts or [])
            ]
            if len(batch_deepstack or ()) != len(expected_deepstack):
                raise RuntimeError(
                    "DeepStack output count differs between batched and "
                    "single-sample forwards"
                )

            comparisons = [("audio", batch_audio, expected_audio)]
            comparisons.extend(
                (
                    f"deepstack_{layer_index}",
                    batch_hidden,
                    expected_hidden,
                )
                for layer_index, (batch_hidden, expected_hidden) in enumerate(
                    zip(batch_deepstack or (), expected_deepstack)
                )
            )
            max_absolute_difference = 0.0
            for name, actual, expected in comparisons:
                if actual.shape != expected.shape:
                    raise RuntimeError(
                        f"{name} shape mismatch: batched={tuple(actual.shape)}, "
                        f"single={tuple(expected.shape)}"
                    )
                difference = float(
                    (actual.float() - expected.float()).abs().max().item()
                )
                max_absolute_difference = max(
                    max_absolute_difference, difference
                )
                if not torch.allclose(
                    actual.float(), expected.float(), rtol=0.05, atol=0.05
                ):
                    raise RuntimeError(
                        f"{name} batch equivalence failed: "
                        f"max_abs_diff={difference:.6f}"
                    )
    finally:
        if was_training:
            moss_model.train()
        torch.cuda.empty_cache()

    result = {
        "performed": True,
        "batch_size": batch_size,
        "audio_frames": [
            int(value) for value in batch["audio_data_seqlens"].tolist()
        ],
        "deepstack_layers": len(batch_deepstack or ()),
        "max_absolute_difference": max_absolute_difference,
    }
    print(f"[deepstack-batch-check] {json.dumps(result)}")
    return result


def main():
    wrapper, trainer_arguments = parse_wrapper_args()
    moss_repo = wrapper.moss_repo.resolve()
    official_script = moss_repo / "finetune/finetune.py"
    if not official_script.is_file():
        raise FileNotFoundError(official_script)
    sys.path.insert(0, moss_repo.as_posix())

    import torch
    from transformers import Trainer, TrainerCallback

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for MOSS-Audio training")

    output_dir = Path(
        argument_value(trainer_arguments, "--output_dir", "output")
    )
    requested_resume = wrapper.resume_from_checkpoint
    resume_path = None
    if requested_resume == "auto":
        resume_path = latest_checkpoint(output_dir)
        if resume_path is None:
            print(f"[resume] no checkpoint found under {output_dir}; starting fresh")
        else:
            print(f"[resume] using {resume_path}")
    elif requested_resume:
        resume_path = Path(requested_resume)
        if not resume_path.is_dir():
            raise FileNotFoundError(resume_path)
        print(f"[resume] using {resume_path}")

    captured = {
        "gradient_checks": 0,
        "max_lora_gradient_norm": 0.0,
        "nonzero_lora_gradient_parameters": 0,
        "loss_history": [],
        "gradient_checkpointing": False,
        "gradient_checkpointing_kwargs": None,
        "input_require_grads_enabled": False,
        "deepstack_non_checkpointed_layers": [],
        "checkpointed_language_layers": [],
        "cache_disabled_configs": [],
        "samplewise_audio_encoder": False,
        "dynamic_padding_validation": None,
        "batch_collator_validation": None,
    }

    class ProfileCallback(TrainerCallback):
        def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
            squared_norm = 0.0
            nonzero = 0
            for name, parameter in model.named_parameters():
                if "lora_" not in name or parameter.grad is None:
                    continue
                norm = float(parameter.grad.detach().float().norm().item())
                squared_norm += norm * norm
                if norm > 0:
                    nonzero += 1
            total_norm = math.sqrt(squared_norm)
            captured["gradient_checks"] += 1
            captured["max_lora_gradient_norm"] = max(
                captured["max_lora_gradient_norm"], total_norm
            )
            captured["nonzero_lora_gradient_parameters"] = max(
                captured["nonzero_lora_gradient_parameters"], nonzero
            )

        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and "loss" in logs:
                captured["loss_history"].append(
                    {"step": int(state.global_step), "loss": float(logs["loss"])}
                )

    original_init = Trainer.__init__
    original_train = Trainer.train

    def patched_init(self, *args, **kwargs):
        callbacks = list(kwargs.pop("callbacks", None) or [])
        callbacks.append(ProfileCallback())
        if kwargs.get("data_collator") is None:
            kwargs["data_collator"] = MossAudioDataCollator()
        original_init(self, *args, callbacks=callbacks, **kwargs)
        captured["trainer"] = self

    def patched_train(self, *args, **kwargs):
        if resume_path is not None:
            kwargs["resume_from_checkpoint"] = resume_path.as_posix()
        moss_model = resolve_moss_model(self.model)
        captured["cache_disabled_configs"] = disable_training_cache(moss_model)
        if wrapper.samplewise_audio_encoder:
            install_samplewise_audio_encoder(moss_model)
            captured["samplewise_audio_encoder"] = True
        if self.args.gradient_checkpointing:
            checkpointing_kwargs = dict(
                self.args.gradient_checkpointing_kwargs or {}
            )
            checkpointing_kwargs["use_reentrant"] = False
            self.args.gradient_checkpointing_kwargs = checkpointing_kwargs
            install_safe_gradient_checkpointing(self.model, captured)
        captured["dynamic_padding_validation"] = validate_dynamic_padding(self)
        captured["batch_collator_validation"] = validate_deepstack_batch(self)
        torch.cuda.reset_peak_memory_stats()
        captured["started_at"] = time.perf_counter()
        result = original_train(self, *args, **kwargs)
        captured["elapsed_seconds"] = time.perf_counter() - captured["started_at"]
        captured["train_metrics"] = dict(result.metrics)
        return result

    Trainer.__init__ = patched_init
    Trainer.train = patched_train

    def restore_trainer():
        Trainer.__init__ = original_init
        Trainer.train = original_train

    atexit.register(restore_trainer)

    module = load_registered_module("moss_official_finetune", official_script)
    module.train()
    restore_trainer()

    if wrapper.require_lora_gradient and (
        captured["gradient_checks"] == 0
        or captured["max_lora_gradient_norm"] <= 0
        or captured["nonzero_lora_gradient_parameters"] == 0
    ):
        raise RuntimeError(
            "LoRA gradient check failed: no non-zero LoRA gradient was observed"
        )

    trainer = captured["trainer"]
    metrics = captured.get("train_metrics", {})
    runtime = float(metrics.get("train_runtime", captured["elapsed_seconds"]))
    steps_per_second = float(metrics.get("train_steps_per_second", 0.0))
    samples_per_second = float(metrics.get("train_samples_per_second", 0.0))
    train_samples = len(trainer.train_dataset)
    epoch_seconds = (
        train_samples / samples_per_second if samples_per_second > 0 else None
    )
    final_checkpoint = latest_checkpoint(output_dir)
    profile = {
        "output_dir": output_dir.as_posix(),
        "resumed_from": resume_path.as_posix() if resume_path else None,
        "global_step": int(trainer.state.global_step),
        "train_runtime_seconds": runtime,
        "step_time_seconds": (
            1.0 / steps_per_second if steps_per_second > 0 else None
        ),
        "train_samples_per_second": samples_per_second,
        "train_loss": metrics.get("train_loss"),
        "estimated_one_epoch_seconds": epoch_seconds,
        "estimated_three_epoch_seconds": (
            3 * epoch_seconds if epoch_seconds is not None else None
        ),
        "peak_vram_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_vram_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "gradient_checks": captured["gradient_checks"],
        "max_lora_gradient_norm": captured["max_lora_gradient_norm"],
        "nonzero_lora_gradient_parameters": captured[
            "nonzero_lora_gradient_parameters"
        ],
        "gradient_checkpointing": captured["gradient_checkpointing"],
        "gradient_checkpointing_kwargs": captured[
            "gradient_checkpointing_kwargs"
        ],
        "input_require_grads_enabled": captured[
            "input_require_grads_enabled"
        ],
        "deepstack_non_checkpointed_layers": captured[
            "deepstack_non_checkpointed_layers"
        ],
        "checkpointed_language_layers": captured[
            "checkpointed_language_layers"
        ],
        "cache_disabled_configs": captured["cache_disabled_configs"],
        "samplewise_audio_encoder": captured["samplewise_audio_encoder"],
        "dynamic_padding_validation": captured[
            "dynamic_padding_validation"
        ],
        "batch_collator_validation": captured[
            "batch_collator_validation"
        ],
        "loss_history": captured["loss_history"],
        "adapter_size_bytes": directory_size(output_dir, recursive=False),
        "latest_checkpoint": (
            final_checkpoint.as_posix() if final_checkpoint else None
        ),
        "latest_checkpoint_size_bytes": (
            directory_size(final_checkpoint) if final_checkpoint else None
        ),
    }
    wrapper.profile_json.parent.mkdir(parents=True, exist_ok=True)
    wrapper.profile_json.write_text(
        json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(profile, ensure_ascii=False, indent=2))
    print(f"[saved] {wrapper.profile_json}")


if __name__ == "__main__":
    main()
