#!/usr/bin/env python3
"""Run deterministic MOSS-Audio inference and save ADD-compatible JSONL."""

import argparse
import gc
import json
import os
import re
import sys
import time
from pathlib import Path

SYSTEM = (
    "You are a senior audio forensics scientist specializing in speech "
    "deepfake detection."
)
USER = (
    "Analyze this audio for authenticity using observable acoustic evidence "
    "from the audio, and produce a structured XML forensic report covering "
    "spectral, prosodic, pronunciation, noise, and other acoustic anomalies, "
    "with a final decision of Real or Fake."
)
PROMPT = f"{SYSTEM}\n\n{USER}"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--moss-repo", type=Path, required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--audio-dir", type=Path, required=True)
    parser.add_argument("--prompt-manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audio-key-prefix", default="data/dev")
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--adaptive-batching", action="store_true")
    parser.add_argument("--min-batch-size", type=int, default=8)
    parser.add_argument("--audio-padding-budget-seconds", type=float)
    parser.add_argument("--validate-batch-samples", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--merge-lora", action="store_true")
    return parser.parse_args()


def percentile(values, quantile):
    if not values:
        raise ValueError("Cannot compute a percentile of an empty sequence")
    ordered = sorted(float(value) for value in values)
    position = quantile * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def choose_adaptive_batch_size(
    pending,
    start,
    duration_by_path,
    max_batch_size,
    min_batch_size,
    padding_budget_seconds,
):
    remaining = len(pending) - start
    if remaining <= 0:
        return 0
    upper = min(max_batch_size, remaining)
    preferred_floor = min(min_batch_size, upper)
    for size in range(upper, preferred_floor - 1, -1):
        max_duration = duration_by_path[pending[start + size - 1]]
        if size * max_duration <= padding_budget_seconds:
            return size
    for size in range(preferred_floor - 1, 0, -1):
        max_duration = duration_by_path[pending[start + size - 1]]
        if size * max_duration <= padding_budget_seconds:
            return size
    return 1


def prepare_adaptive_batches(pending, args, tqdm):
    import soundfile as sf

    duration_by_path = {}
    for path in tqdm(
        pending,
        desc="Read audio durations",
        unit="file",
        dynamic_ncols=True,
    ):
        info = sf.info(path)
        if info.samplerate <= 0 or info.frames <= 0:
            raise ValueError(f"Invalid audio metadata: {path}")
        duration_by_path[path] = float(info.frames / info.samplerate)

    pending = sorted(
        pending,
        key=lambda path: (duration_by_path[path], path.name),
    )
    durations = list(duration_by_path.values())
    reference_duration = percentile(durations, 0.75)
    padding_budget_seconds = args.audio_padding_budget_seconds
    if padding_budget_seconds is None:
        padding_budget_seconds = args.batch_size * reference_duration
    print(
        "[adaptive-batching] "
        f"max_batch={args.batch_size} min_batch={args.min_batch_size} "
        f"padding_budget={padding_budget_seconds:.1f}s "
        f"duration_p50={percentile(durations, 0.50):.2f}s "
        f"p75={reference_duration:.2f}s "
        f"p95={percentile(durations, 0.95):.2f}s "
        f"max={max(durations):.2f}s"
    )
    return pending, duration_by_path, float(padding_budget_seconds)


def prepare_batch(processor, audio_paths, prompts, device):
    import torch
    from src.audio_io import load_audio

    if len(audio_paths) != len(prompts):
        raise ValueError("audio_paths and prompts must have the same length")
    features = []
    for audio_path, prompt in zip(audio_paths, prompts):
        raw_audio = load_audio(
            audio_path.as_posix(),
            sample_rate=processor.config.mel_sr,
        )
        item = processor(
            text=prompt,
            audios=[raw_audio],
            return_tensors="pt",
        )
        item["audio_input_mask"] = (
            item["input_ids"] == processor.audio_token_id
        )
        features.append(item)

    pad_token_id = processor.tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = processor.tokenizer.eos_token_id
    if pad_token_id is None:
        raise RuntimeError("Tokenizer has neither pad_token_id nor eos_token_id")

    batch_size = len(features)
    max_text_length = max(int(item["input_ids"].shape[1]) for item in features)
    max_audio_frames = max(int(item["audio_data"].shape[-1]) for item in features)
    mel_bins = int(features[0]["audio_data"].shape[1])

    input_ids = torch.full(
        (batch_size, max_text_length),
        int(pad_token_id),
        dtype=features[0]["input_ids"].dtype,
    )
    attention_mask = torch.zeros(
        (batch_size, max_text_length),
        dtype=features[0]["attention_mask"].dtype,
    )
    audio_input_mask = torch.zeros(
        (batch_size, max_text_length),
        dtype=torch.bool,
    )
    audio_data = torch.zeros(
        (batch_size, mel_bins, max_audio_frames),
        dtype=features[0]["audio_data"].dtype,
    )
    audio_data_seqlens = torch.empty(batch_size, dtype=torch.long)

    for index, item in enumerate(features):
        text_length = int(item["input_ids"].shape[1])
        audio_frames = int(item["audio_data_seqlens"].reshape(-1)[0].item())
        input_ids[index, -text_length:] = item["input_ids"][0]
        attention_mask[index, -text_length:] = item["attention_mask"][0]
        audio_input_mask[index, -text_length:] = item["audio_input_mask"][0]
        audio_data[index, :, :audio_frames] = item["audio_data"][0, :, :audio_frames]
        audio_data_seqlens[index] = audio_frames

    batch = {
        "input_ids": input_ids.to(device),
        "attention_mask": attention_mask.to(device),
        "audio_input_mask": audio_input_mask.to(device),
        "audio_data": audio_data.to(device=device, dtype=torch.bfloat16),
        "audio_data_seqlens": audio_data_seqlens.to(device),
    }
    return batch, int(pad_token_id)


def generate_batch(model, processor, audio_paths, prompts, args):
    import torch

    inputs, pad_token_id = prepare_batch(
        processor, audio_paths, prompts, args.device
    )
    input_width = int(inputs["input_ids"].shape[1])
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            num_beams=1,
            do_sample=False,
            use_cache=True,
            pad_token_id=pad_token_id,
        )
    generated = output_ids[:, input_width:]
    responses = processor.batch_decode(generated, skip_special_tokens=True)
    token_count = sum(
        len(processor.tokenizer.encode(response, add_special_tokens=False))
        for response in responses
    )
    return responses, token_count


def extract_decision(response):
    matches = re.findall(
        r"<Decision>\s*(real|fake)\s*</Decision>", response, re.I
    )
    return matches[0].lower() if len(matches) == 1 else None


def extract_evidence(response):
    match = re.search(r"<Evidence>(.*?)</Evidence>", response, re.I | re.S)
    if match is None:
        return ""
    text = re.sub(r"<[^>]+>", " ", match.group(1))
    return re.sub(r"\s+", " ", text).strip()


def valid_xml_response(response):
    decisions = re.findall(
        r"<Decision>\s*(real|fake)\s*</Decision>", response, re.I
    )
    evidence = re.findall(r"<Evidence>(.*?)</Evidence>", response, re.I | re.S)
    return len(decisions) == 1 and len(evidence) == 1 and bool(evidence[0].strip())


def validate_batch_generation(
    model, processor, audio_paths, prompt_by_id, args
):
    from tqdm.auto import tqdm

    single_responses = []
    single_progress = tqdm(
        audio_paths,
        desc="batch-check single",
        unit="sample",
        dynamic_ncols=True,
    )
    for audio_path in single_progress:
        responses, _ = generate_batch(
            model,
            processor,
            [audio_path],
            [prompt_by_id[audio_path.stem]],
            args,
        )
        single_responses.extend(responses)

    batched_responses = []
    batch_progress = tqdm(
        total=len(audio_paths),
        desc=f"batch-check batch={args.batch_size}",
        unit="sample",
        dynamic_ncols=True,
    )
    for start in range(0, len(audio_paths), args.batch_size):
        batch_paths = audio_paths[start : start + args.batch_size]
        responses, _ = generate_batch(
            model,
            processor,
            batch_paths,
            [prompt_by_id[path.stem] for path in batch_paths],
            args,
        )
        batched_responses.extend(responses)
        batch_progress.update(len(batch_paths))
    batch_progress.close()

    rows = []
    for audio_path, single, batched in zip(
        audio_paths, single_responses, batched_responses
    ):
        rows.append(
            {
                "id": audio_path.stem,
                "exact_match": single == batched,
                "single_xml_valid": valid_xml_response(single),
                "batch_xml_valid": valid_xml_response(batched),
                "single_decision": extract_decision(single),
                "batch_decision": extract_decision(batched),
                "single_evidence": extract_evidence(single),
                "batch_evidence": extract_evidence(batched),
            }
        )

    summary = {
        "samples": len(rows),
        "batch_size": args.batch_size,
        "exact_matches": sum(row["exact_match"] for row in rows),
        "decision_matches": sum(
            row["single_decision"] is not None
            and row["single_decision"] == row["batch_decision"]
            for row in rows
        ),
        "single_xml_valid": sum(row["single_xml_valid"] for row in rows),
        "batch_xml_valid": sum(row["batch_xml_valid"] for row in rows),
        "safe_for_exact_reproducibility": all(
            row["exact_match"] for row in rows
        ),
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    printable = dict(summary)
    printable["rows"] = [
        {
            key: value
            for key, value in row.items()
            if key not in {"single_evidence", "batch_evidence"}
        }
        for row in rows
    ]
    print(
        f"[batch-validation] "
        f"{json.dumps(printable, ensure_ascii=False, indent=2)}"
    )
    print(f"[batch-validation] saved evidence pairs to {args.output}")
    if summary["batch_xml_valid"] != len(rows):
        raise RuntimeError("Batch validation failed: batch output contains invalid XML")
    if summary["decision_matches"] != len(rows):
        print("[batch-validation] WARNING: at least one Decision changed")
    if not summary["safe_for_exact_reproducibility"]:
        print(
            "[batch-validation] WARNING: some generated texts differ from "
            "batch size 1; compare reference BERTScore before using batching"
        )


def completed_ids(path):
    completed = set()
    if not path.is_file():
        return completed
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at {path}:{line_number}"
                ) from error
            file_id = row.get("id")
            if not file_id or file_id in completed:
                raise ValueError(
                    f"Missing or duplicate id at {path}:{line_number}"
                )
            completed.add(file_id)
    return completed


def load_prompt_manifest(path):
    prompts = {}
    with path.open(encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at {path}:{line_number}"
                ) from error
            file_id = row.get("id")
            messages = [
                message
                for message in row.get("conversation", [])
                if message.get("role") == "user"
                and message.get("message_type") == "text"
            ]
            if not file_id or file_id in prompts or len(messages) != 1:
                raise ValueError(
                    f"Expected a unique id and one user text message at "
                    f"{path}:{line_number}"
                )
            content = messages[0].get("content")
            if not isinstance(content, str) or not content.strip():
                raise ValueError(f"Empty prompt at {path}:{line_number}")
            prompts[file_id] = content
    if not prompts:
        raise ValueError(f"Prompt manifest is empty: {path}")
    return prompts


def main():
    args = parse_args()
    import torch
    from tqdm.auto import tqdm

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for MOSS-Audio inference")
    if args.max_new_tokens <= 0:
        raise ValueError("--max-new-tokens must be positive")
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    if args.adaptive_batching:
        if args.min_batch_size <= 0:
            raise ValueError("--min-batch-size must be positive")
        if args.min_batch_size > args.batch_size:
            raise ValueError(
                "--min-batch-size cannot exceed --batch-size"
            )
        if (
            args.audio_padding_budget_seconds is not None
            and args.audio_padding_budget_seconds <= 0
        ):
            raise ValueError(
                "--audio-padding-budget-seconds must be positive"
            )
    if args.validate_batch_samples < 0:
        raise ValueError("--validate-batch-samples cannot be negative")
    if args.validate_batch_samples and args.batch_size <= 1:
        raise ValueError("Batch validation requires --batch-size greater than 1")
    if args.validate_batch_samples and args.adaptive_batching:
        raise ValueError(
            "--adaptive-batching cannot be combined with "
            "--validate-batch-samples"
        )

    moss_repo = args.moss_repo.resolve()
    sys.path.insert(0, moss_repo.as_posix())
    from peft import PeftModel
    from src.configuration_moss_audio import MossAudioConfig
    from src.modeling_moss_audio import MossAudioModel
    from src.processing_moss_audio import MossAudioProcessor

    audio_files = sorted(args.audio_dir.glob("*.wav"))
    if not audio_files:
        raise FileNotFoundError(f"No WAV files found in {args.audio_dir}")
    if not args.adapter_dir.is_dir():
        raise FileNotFoundError(args.adapter_dir)

    audio_ids = {path.stem for path in audio_files}
    if args.prompt_manifest is None:
        prompt_by_id = {file_id: PROMPT for file_id in audio_ids}
    else:
        prompt_by_id = load_prompt_manifest(args.prompt_manifest)
        missing = audio_ids - set(prompt_by_id)
        unexpected = set(prompt_by_id) - audio_ids
        if missing or unexpected:
            raise ValueError(
                "Prompt manifest IDs do not match audio IDs: "
                f"missing={sorted(missing)[:5]}, "
                f"unexpected={sorted(unexpected)[:5]}"
            )
        print(f"[data] per-sample prompts: {args.prompt_manifest}")

    if args.validate_batch_samples:
        done = set()
        pending = audio_files[: args.validate_batch_samples]
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.output.exists() and not args.resume:
            raise FileExistsError(
                f"Output already exists: {args.output}; pass --resume to continue"
            )
        done = completed_ids(args.output) if args.resume else set()
        unexpected = done - audio_ids
        if unexpected:
            raise ValueError(
                f"Output contains unexpected ids: {sorted(unexpected)[:5]}"
            )
        pending = [path for path in audio_files if path.stem not in done]
    print(
        f"[data] total={len(audio_files)} completed={len(done)} "
        f"pending={len(pending)}"
    )
    if not pending:
        print(f"[done] already complete: {args.output}")
        return

    duration_by_path = {}
    padding_budget_seconds = None
    if args.adaptive_batching:
        pending, duration_by_path, padding_budget_seconds = (
            prepare_adaptive_batches(pending, args, tqdm)
        )

    config = MossAudioConfig.from_pretrained(args.model_dir)
    for item in (config, getattr(config, "language_config", None)):
        if item is not None:
            item._attn_implementation = "sdpa"

    print(f"[load] base model: {args.model_dir}")
    model = MossAudioModel.from_pretrained(
        args.model_dir,
        config=config,
        dtype=torch.bfloat16,
        device_map=args.device,
    )
    print(f"[load] LoRA adapter: {args.adapter_dir}")
    model = PeftModel.from_pretrained(model, args.adapter_dir.as_posix())
    if args.merge_lora:
        print("[load] merging LoRA adapter into the base model")
        model = model.merge_and_unload(safe_merge=True)
        print("[load] LoRA merge complete")
    model.eval()
    processor = MossAudioProcessor.from_pretrained(
        args.model_dir,
        trust_remote_code=True,
        enable_time_marker=True,
    )

    if args.validate_batch_samples:
        validate_batch_generation(
            model, processor, pending, prompt_by_id, args
        )
        return

    start = time.monotonic()
    generated_tokens = 0
    prefix = args.audio_key_prefix.rstrip("/")
    progress = tqdm(
        total=len(audio_files),
        initial=len(done),
        desc="MOSS inference",
        unit="sample",
        dynamic_ncols=True,
    )
    pending_index = 0
    adaptive_max_batch_size = args.batch_size
    oom_retries = 0
    while pending_index < len(pending):
        if args.adaptive_batching:
            batch_size = choose_adaptive_batch_size(
                pending,
                pending_index,
                duration_by_path,
                adaptive_max_batch_size,
                args.min_batch_size,
                padding_budget_seconds,
            )
        else:
            batch_size = min(
                args.batch_size,
                len(pending) - pending_index,
            )
        batch_paths = pending[
            pending_index : pending_index + batch_size
        ]
        while True:
            try:
                responses, batch_tokens = generate_batch(
                    model,
                    processor,
                    batch_paths,
                    [prompt_by_id[path.stem] for path in batch_paths],
                    args,
                )
                break
            except torch.cuda.OutOfMemoryError:
                if not args.adaptive_batching or len(batch_paths) <= 1:
                    raise
                failed_batch_size = len(batch_paths)
                retry_batch_size = max(1, failed_batch_size // 2)
                adaptive_max_batch_size = min(
                    adaptive_max_batch_size,
                    retry_batch_size,
                )
                batch_paths = batch_paths[:retry_batch_size]
                oom_retries += 1
                gc.collect()
                torch.cuda.empty_cache()
                print(
                    "\n[adaptive-batching] CUDA OOM: "
                    f"retrying batch {failed_batch_size}->"
                    f"{retry_batch_size}; remaining batches capped at "
                    f"{adaptive_max_batch_size}",
                    flush=True,
                )

        generated_tokens += batch_tokens
        with args.output.open("a", encoding="utf-8", buffering=1) as handle:
            for audio_path, response in zip(batch_paths, responses):
                row = {
                    "id": audio_path.stem,
                    "audios": [f"{prefix}/{audio_path.name}"],
                    "response": response,
                }
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        progress.update(len(batch_paths))
        pending_index += len(batch_paths)
        if args.adaptive_batching:
            max_duration = max(
                duration_by_path[path] for path in batch_paths
            )
            progress.set_postfix(
                batch=len(batch_paths),
                max_s=f"{max_duration:.1f}",
                padded_s=f"{len(batch_paths) * max_duration:.1f}",
                tokens=generated_tokens,
                oom=oom_retries,
            )
        else:
            progress.set_postfix(tokens=generated_tokens)

    progress.close()

    elapsed = time.monotonic() - start
    print(
        f"[done] {len(pending)} new samples in {elapsed:.1f}s "
        f"({len(pending) / elapsed:.4f} samples/s); output={args.output}"
    )


if __name__ == "__main__":
    main()
