"""로컬 모델 설정(agent/llm.py)과 실행 조건 기록(eval/run_info.py).

모델과 Ollama 서버는 부르지 않는다.
"""

from __future__ import annotations

import json
import sys
import types

import pytest

import eval.run_eval as run_eval
import eval.run_info as run_info
from agent.llm import DEFAULT_OLLAMA_NUM_CTX, make_llm, ollama_settings
from eval.score import _meta_lines
from tests.test_eval import CASES
from tests.test_graph import RANGE_TOOL, ScriptedChatModel, required_rule, tool_call

TAG = "tiny:1b"
GIGABYTE = 10**9


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in ("OLLAMA_THINK", "OLLAMA_NUM_CTX", "OLLAMA_NUM_PREDICT", "OLLAMA_HOST"):
        monkeypatch.delenv(name, raising=False)


def fake_ollama(monkeypatch, loaded: bool = True) -> list[tuple]:
    """Ollama API 응답을 흉내 낸다. 부른 (경로, payload) 를 돌려주는 목록에 쌓는다."""
    model = {"name": TAG, "model": TAG, "size": 3 * GIGABYTE, "digest": "abcdef0123456789"}
    running = model | {"size": 4 * GIGABYTE, "size_vram": 4 * GIGABYTE, "context_length": 8192}
    answers = {
        "/api/show": {"details": {"quantization_level": "Q4_K_M", "parameter_size": "1.0B"}},
        "/api/tags": {"models": [{"name": "other:latest", "size": 1}, model]},
        "/api/ps": {"models": [running] if loaded else []},
        "/api/version": {"version": "9.9.9"},
    }
    calls: list[tuple] = []

    def api(path: str, payload: dict | None = None):
        calls.append((path, payload))
        return answers[path]

    monkeypatch.setattr(run_info, "_ollama_api", api)
    return calls


def test_ollama_settings_default_to_thinking_off_and_8192():
    assert ollama_settings() == {"think": False, "num_ctx": 8192, "num_predict": 256}
    assert DEFAULT_OLLAMA_NUM_CTX == 8192


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("false", False), ("FALSE", False), ("0", False), ("true", True), ("on", True)]
    + [("default", None), ("", False), ("  ", False)],
)
def test_ollama_think_is_read_from_env(monkeypatch, raw, expected):
    monkeypatch.setenv("OLLAMA_THINK", raw)

    assert ollama_settings()["think"] is expected


def test_ollama_num_ctx_is_read_from_env(monkeypatch):
    monkeypatch.setenv("OLLAMA_NUM_CTX", "4096")

    assert ollama_settings()["num_ctx"] == 4096


def test_ollama_num_predict_is_read_from_env(monkeypatch):
    monkeypatch.setenv("OLLAMA_NUM_PREDICT", "512")

    assert ollama_settings()["num_predict"] == 512


@pytest.mark.parametrize(
    ("name", "value"),
    [("OLLAMA_THINK", "maybe"), ("OLLAMA_NUM_CTX", "8k"), ("OLLAMA_NUM_CTX", "0")]
    + [("OLLAMA_NUM_PREDICT", "-1"), ("OLLAMA_NUM_PREDICT", "0")],
)
def test_bad_ollama_settings_stop_with_a_message(monkeypatch, name, value):
    monkeypatch.setenv(name, value)

    with pytest.raises(SystemExit, match=name):
        ollama_settings()


def test_make_llm_passes_thinking_and_context_length_to_chat_ollama(monkeypatch):
    """langchain-ollama 없이도 돈다 (CI 는 local extra 를 설치하지 않는다)."""
    created = {}
    fake_module = types.SimpleNamespace(ChatOllama=lambda **kwargs: created.update(kwargs) or "llm")
    monkeypatch.setitem(sys.modules, "langchain_ollama", fake_module)
    monkeypatch.setenv("OLLAMA_NUM_CTX", "2048")
    monkeypatch.setenv("OLLAMA_HOST", "http://box:11434")

    assert make_llm(f"ollama:{TAG}") == "llm"

    assert created == {
        "model": TAG,
        "temperature": 0,
        "base_url": "http://box:11434",
        "reasoning": False,
        "num_ctx": 2048,
        "num_predict": 256,
    }


def test_installed_chat_ollama_accepts_the_settings():
    """설치된 langchain-ollama 가 reasoning, num_ctx, num_predict 를 받는지. 없으면 건너뛴다."""
    pytest.importorskip("langchain_ollama")

    llm = make_llm(f"ollama:{TAG}")

    assert (llm.reasoning, llm.num_ctx, llm.temperature) == (False, 8192, 0)
    assert llm.num_predict == 256


def test_model_info_for_ollama_has_tag_quantization_context_and_thinking(monkeypatch):
    calls = fake_ollama(monkeypatch)
    monkeypatch.setenv("OLLAMA_THINK", "default")

    info = run_info.model_info(f"ollama:{TAG}")

    assert info == {
        "model_tag": TAG,
        "quantization": "Q4_K_M",
        "num_ctx": 8192,
        "num_predict": 256,
        "think": None,
        "ollama": {
            "version": "9.9.9",
            "parameter_size": "1.0B",
            "size_bytes": 3 * GIGABYTE,
            "digest": "abcdef012345",
        },
    }
    assert ("/api/show", {"model": TAG}) in calls


def test_model_info_for_a_cloud_model_leaves_local_fields_empty(monkeypatch):
    calls = fake_ollama(monkeypatch)

    info = run_info.model_info("openai:gpt-4o-mini")

    assert info == {
        "model_tag": "gpt-4o-mini",
        "quantization": None,
        "num_ctx": None,
        "num_predict": None,
        "think": None,
    }
    assert calls == []


def test_model_info_survives_an_unreachable_ollama(monkeypatch):
    monkeypatch.setattr(run_info, "_ollama_api", lambda *_: None)

    info = run_info.model_info(f"ollama:{TAG}")

    assert (info["model_tag"], info["quantization"], info["num_ctx"]) == (TAG, None, 8192)
    assert info["ollama"] == {
        "version": None,
        "parameter_size": None,
        "size_bytes": None,
        "digest": None,
    }
    assert run_info.ollama_loaded(TAG) is None


def test_ollama_api_returns_none_when_the_server_is_down(monkeypatch):
    monkeypatch.setenv(
        "OLLAMA_HOST", "127.0.0.1:9"
    )  # 스킴 없는 주소도 받는다. 9번 포트는 닫혀 있다
    monkeypatch.setattr(run_info, "TIMEOUT_SECONDS", 1)

    assert run_info._ollama_url("/api/ps") == "http://127.0.0.1:9/api/ps"
    assert run_info._ollama_api("/api/ps") is None


def test_ollama_loaded_reports_memory_and_gpu_share(monkeypatch):
    fake_ollama(monkeypatch)

    assert run_info.ollama_loaded(TAG) == {
        "size_bytes": 4 * GIGABYTE,
        "size_vram_bytes": 4 * GIGABYTE,
        "gpu_percent": 100,
        "context_length": 8192,
    }
    fake_ollama(monkeypatch, loaded=False)
    assert run_info.ollama_loaded(TAG) is None


def test_hardware_info_has_cpu_ram_and_gpus(monkeypatch):
    smi = "NVIDIA GeForce RTX 3080, 10240, 560.94\nNVIDIA Tesla T4, 15360, 550.10"
    monkeypatch.setattr(run_info, "_run", lambda command: smi if command[0] == "nvidia-smi" else "")

    hardware = run_info.hardware_info()

    assert set(hardware) == {"os", "cpu", "ram_gb", "gpus"}
    assert hardware["os"]
    assert hardware["gpus"] == [
        {"name": "NVIDIA GeForce RTX 3080", "vram_mb": 10240, "driver": "560.94"},
        {"name": "NVIDIA Tesla T4", "vram_mb": 15360, "driver": "550.10"},
    ]


def test_hardware_info_without_a_gpu_tool_has_an_empty_gpu_list(monkeypatch):
    monkeypatch.setattr(run_info, "_run", lambda _: None)

    assert run_info.hardware_info()["gpus"] == []


def test_run_eval_meta_records_model_conditions_and_hardware(tmp_path, monkeypatch):
    fake_ollama(monkeypatch)
    hardware = {"os": "TestOS", "cpu": "Test CPU", "ram_gb": 8.0, "gpus": []}
    monkeypatch.setattr(run_eval, "hardware_info", lambda: hardware)
    arg, rule = required_rule(RANGE_TOOL)
    dataset = tmp_path / "set.jsonl"
    dataset.write_text(json.dumps(CASES[0], ensure_ascii=False) + "\n", encoding="utf-8")
    out = tmp_path / "out.jsonl"
    model = ScriptedChatModel(responses=[tool_call(RANGE_TOOL, {arg: rule["maximum"]})])
    monkeypatch.setattr(run_eval, "load_dotenv", lambda *_: None)
    monkeypatch.setattr(run_eval, "make_llm", lambda _: model)
    argv = ["run_eval.py", "--dataset", str(dataset), "--model", f"ollama:{TAG}", "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)

    assert run_eval.main() == 0

    meta = json.loads(out.with_suffix(".meta.json").read_text(encoding="utf-8"))
    assert (meta["model"], meta["model_tag"]) == (f"ollama:{TAG}", TAG)
    assert (meta["quantization"], meta["num_ctx"], meta["think"]) == ("Q4_K_M", 8192, False)
    assert meta["num_predict"] == 256
    assert meta["ollama"]["loaded"]["gpu_percent"] == 100
    assert meta["hardware"] == hardware


def test_score_summary_shows_local_conditions_and_hardware():
    meta = {
        "model": f"ollama:{TAG}",
        "quantization": "Q4_K_M",
        "num_ctx": 8192,
        "num_predict": 256,
        "think": False,
        "ollama": {
            "size_bytes": 3 * GIGABYTE,
            "loaded": {"size_bytes": 4 * GIGABYTE, "gpu_percent": 100, "context_length": 8192},
        },
        "hardware": {
            "os": "TestOS",
            "cpu": "Test CPU",
            "ram_gb": 8.0,
            "gpus": [{"name": "Test GPU", "vram_mb": 10240, "driver": "1"}],
        },
    }

    text = "\n".join(_meta_lines(meta))

    conditions = "- 양자화: Q4_K_M, 컨텍스트 길이: 8192, 출력 길이 한도: 256, thinking: 끔"
    assert f"{conditions}, 모델 파일: 3.0GB" in text
    # 출력 길이 한도를 남기지 않은 옛 기록은 "-" 로 보인다
    del meta["num_predict"]
    assert "출력 길이 한도: -," in "\n".join(_meta_lines(meta))
    assert "- 메모리 사용: 4.0GB (GPU 100%), 적용된 컨텍스트 길이: 8192" in text
    assert "- 장비: Test CPU / RAM 8.0GB / GPU Test GPU 10240MB / TestOS" in text


def test_score_summary_keeps_old_and_cloud_meta_short():
    old = {"model": "openai:gpt-4o-mini", "temperature": 0, "datasets": ["a.jsonl"], "cases": 1}
    cloud = old | {"model_tag": "gpt-4o-mini", "quantization": None, "num_ctx": None, "think": None}

    assert len(_meta_lines(old)) == len(_meta_lines(cloud)) == 5
    assert not any("양자화" in line for line in _meta_lines(cloud))
