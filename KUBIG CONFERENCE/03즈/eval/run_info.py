"""실행 조건 기록: 모델 정보(태그, 양자화 등급, 컨텍스트 길이, 출력 길이 한도, thinking 여부)와
장비 사양.

run_eval.py 가 .meta.json 에 넣는다. 리포트 필수 항목(모델 태그·양자화, 장비)을 손으로 옮겨 적다가
빠뜨리거나 틀리지 않게 하려는 것이다. 알아낼 수 없는 값은 None 으로 남기고 실행은 멈추지 않는다.

Ollama 모델 정보는 Ollama 서버(OLLAMA_HOST)의 HTTP API 에서 읽는다.
    /api/show     양자화 등급, 파라미터 수
    /api/tags     모델 파일 크기, digest
    /api/ps       지금 올라가 있는 모델의 메모리 사용량, GPU 에 올라간 크기, 실제 컨텍스트 길이
    /api/version  Ollama 버전
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import urllib.request
from pathlib import Path

from agent.llm import ollama_settings

DEFAULT_OLLAMA_HOST = "http://localhost:11434"
TIMEOUT_SECONDS = 10


def _ollama_url(path: str) -> str:
    host = os.environ.get("OLLAMA_HOST", "").strip() or DEFAULT_OLLAMA_HOST
    if "://" not in host:
        host = f"http://{host}"
    return host.rstrip("/") + path


def _ollama_api(path: str, payload: dict | None = None) -> dict | None:
    """Ollama API 를 한 번 부른다. payload 가 있으면 POST. 실패하면 None."""
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(_ollama_url(path), data=data)
    if data is not None:
        request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            return json.loads(response.read().decode("utf-8"))
    except (OSError, ValueError):  # 연결 실패(URLError 는 OSError), 깨진 응답
        return None


def _find_model(models: list[dict], tag: str) -> dict | None:
    """/api/tags, /api/ps 의 목록에서 태그가 같은 모델. 태그에 ':' 가 없으면 ':latest'."""
    wanted = tag if ":" in tag else f"{tag}:latest"
    for model in models:
        if wanted in (model.get("name"), model.get("model")):
            return model
    return None


def ollama_loaded(tag: str) -> dict | None:
    """지금 메모리에 올라가 있는 모델의 사용량. 안 올라가 있거나 알 수 없으면 None.

    size_bytes 는 모델이 쓰는 메모리 전체, size_vram_bytes 는 그중 GPU 에 올라간 크기다.
    둘이 같으면 GPU 에 100% 올라간 것이다 (`ollama ps` 의 PROCESSOR 칸과 같은 정보).
    context_length 는 실제로 적용된 컨텍스트 길이다.
    """
    listing = _ollama_api("/api/ps") or {}
    loaded = _find_model(listing.get("models") or [], tag)
    if loaded is None:
        return None
    size, size_vram = loaded.get("size"), loaded.get("size_vram")
    on_gpu = round(size_vram / size * 100) if size and size_vram is not None else None
    return {
        "size_bytes": size,
        "size_vram_bytes": size_vram,
        "gpu_percent": on_gpu,
        "context_length": loaded.get("context_length"),
    }


def model_info(model_id: str) -> dict:
    """ "provider:model" 의 실행 조건.

    model_tag     provider 를 뗀 모델 이름 (Ollama 면 태그, 예: qwen3.5:4b)
    quantization  양자화 등급 (예: Q4_K_M). Ollama 가 아니거나 알 수 없으면 None
    num_ctx       요청한 컨텍스트 길이. Ollama 가 아니면 None
    num_predict   요청한 출력 길이 한도(토큰). Ollama 가 아니면 None
    think         thinking 사용 여부. None 이면 모델 기본값 (Ollama 가 아니면 설정하지 않음)
    ollama        Ollama 일 때만: 버전, 파라미터 수, 모델 파일 크기, digest
    """
    provider, _, tag = model_id.partition(":")
    info: dict = {
        "model_tag": tag,
        "quantization": None,
        "num_ctx": None,
        "num_predict": None,
        "think": None,
    }
    if provider != "ollama":
        return info
    settings = ollama_settings()
    details = (_ollama_api("/api/show", {"model": tag}) or {}).get("details") or {}
    listed = _find_model((_ollama_api("/api/tags") or {}).get("models") or [], tag) or {}
    return info | {
        "quantization": details.get("quantization_level"),
        "num_ctx": settings["num_ctx"],
        "num_predict": settings["num_predict"],
        "think": settings["think"],
        "ollama": {
            "version": (_ollama_api("/api/version") or {}).get("version"),
            "parameter_size": details.get("parameter_size"),
            "size_bytes": listed.get("size"),
            "digest": (listed.get("digest") or "")[:12] or None,
        },
    }


def _run(command: list[str]) -> str | None:
    """명령의 표준 출력. 명령이 없거나 실패하면 None."""
    try:
        done = subprocess.run(
            command, capture_output=True, text=True, check=False, timeout=TIMEOUT_SECONDS
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 and done.stdout.strip() else None


def _cpu_name() -> str | None:
    try:
        if sys.platform == "win32":
            import winreg

            path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        if sys.platform == "darwin":
            return _run(["sysctl", "-n", "machdep.cpu.brand_string"])
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def _ram_gb() -> float | None:
    """설치된 메모리(GB)."""
    try:
        if sys.platform == "win32":
            import ctypes

            kilobytes = ctypes.c_ulonglong(0)
            if not ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(
                ctypes.byref(kilobytes)
            ):
                return None
            total = kilobytes.value * 1024
        elif sys.platform == "darwin":
            total = int(_run(["sysctl", "-n", "hw.memsize"]) or 0)
        else:
            total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (OSError, ValueError, AttributeError):
        return None
    return round(total / 2**30, 1) if total else None


def _gpus() -> list[dict]:
    """NVIDIA GPU 목록 [{name, vram_mb, driver}]. nvidia-smi 가 없으면 빈 목록."""
    query = "--query-gpu=name,memory.total,driver_version"
    output = _run(["nvidia-smi", query, "--format=csv,noheader,nounits"])
    gpus = []
    for line in (output or "").splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 3:
            continue
        name, memory, driver = parts
        gpus.append(
            {"name": name, "vram_mb": int(memory) if memory.isdigit() else None, "driver": driver}
        )
    return gpus


def hardware_info() -> dict:
    """실행한 장비 {os, cpu, ram_gb, gpus}. 클라우드 모델이면 호출한 쪽 장비일 뿐이다."""
    return {
        "os": platform.platform(),
        "cpu": _cpu_name(),
        "ram_gb": _ram_gb(),
        "gpus": _gpus(),
    }
