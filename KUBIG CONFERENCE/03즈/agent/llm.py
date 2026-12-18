"""채팅 모델 만들기. 클라우드 ↔ 로컬 교체는 여기의 식별자만 바꾸면 된다.

식별자는 "provider:model" 형식. provider 는 openai | google | ollama.
    openai:gpt-4o-mini      google:gemini-2.5-flash      ollama:qwen3:4b
식별자를 안 주면 .env 의 LLM_PROVIDER, LLM_MODEL 을 쓴다.

Ollama 모델에는 .env 의 세 값을 더 적용한다 (ollama_settings).
    OLLAMA_THINK        thinking(추론) 사용 여부. false(기본) | true | default(모델 기본값에 맡김)
    OLLAMA_NUM_CTX      컨텍스트 길이(토큰). 기본 8192
    OLLAMA_NUM_PREDICT  한 번에 내는 출력 길이 한도(토큰). 기본 256
"""

from __future__ import annotations

import os

PROVIDERS = ("openai", "google", "ollama")

DEFAULT_OLLAMA_NUM_CTX = 8192
DEFAULT_OLLAMA_NUM_PREDICT = 256
_THINK_VALUES = {
    "false": False,
    "0": False,
    "off": False,
    "no": False,
    "true": True,
    "1": True,
    "on": True,
    "yes": True,
    "default": None,
}


def resolve_model_id(model_id: str | None = None) -> str:
    """ "provider:model" 로 정리한다. None 이면 환경 변수에서 읽는다."""
    if not model_id:
        provider = os.environ.get("LLM_PROVIDER", "").strip().lower()
        model = os.environ.get("LLM_MODEL", "").strip()
        if not provider or not model:
            raise SystemExit(".env 에 LLM_PROVIDER 와 LLM_MODEL 을 넣어 주세요 (.env.example 참고)")
        model_id = f"{provider}:{model}"
    provider, sep, model = model_id.partition(":")
    if not sep or not model or provider.lower() not in PROVIDERS:
        raise SystemExit(
            f"모델 식별자는 provider:model 형식이고 provider 는 {PROVIDERS} 중 하나: {model_id!r}"
        )
    return f"{provider.lower()}:{model}"


def tool_bind_options(llm) -> dict:
    """llm.bind_tools(...) 에 더 넘길 옵션.

    OpenAI 모델은 한 턴에 도구 호출을 여러 개 낼 수 있다(parallel tool calls). 에이전트는
    첫 번째만 실행하므로, 처음부터 하나만 내도록 끈다. 이 설정이 없는 쪽(Ollama, Google)은
    그대로 두고 그래프가 첫 번째 호출만 쓴다.
    """
    if type(llm).__module__.startswith("langchain_openai"):
        return {"parallel_tool_calls": False}
    return {}


def ollama_settings() -> dict:
    """Ollama 모델에 적용할 설정 {"think", "num_ctx", "num_predict"}. 환경 변수에서 읽는다.

    think 는 기본이 False 다. 모델은 도구와 값만 고르면 되는데 thinking 이 켜져 있으면 응답이
    느려지고 출력 토큰이 늘어난다. None(OLLAMA_THINK=default)이면 모델 기본값에 맡긴다.
    num_ctx 는 Ollama 기본값이 장비에 따라 달라지므로 고정한다. 입력이 이 길이를 넘으면 앞부분
    (시스템 프롬프트, 도구 정의)이 말없이 잘린다.
    num_predict 는 한 번에 내는 출력 토큰 수의 한도다. 도구 호출 하나나 한 문장이면 충분한데,
    한도가 없으면 작은 모델이 출력을 끝내지 못하고 수십 초를 쓰는 턴이 생긴다. 한도에 닿으면
    출력이 거기서 잘린다. thinking 을 켜면 추론도 이 한도 안에서 나오므로 값을 키워야 한다.
    """
    raw_think = os.environ.get("OLLAMA_THINK", "").strip().lower() or "false"
    if raw_think not in _THINK_VALUES:
        raise SystemExit(f"OLLAMA_THINK 는 false | true | default 중 하나: {raw_think!r}")
    raw_ctx = os.environ.get("OLLAMA_NUM_CTX", "").strip() or str(DEFAULT_OLLAMA_NUM_CTX)
    if not raw_ctx.isdigit() or int(raw_ctx) < 1:
        raise SystemExit(f"OLLAMA_NUM_CTX 는 1 이상의 정수: {raw_ctx!r}")
    raw_predict = os.environ.get("OLLAMA_NUM_PREDICT", "").strip() or str(
        DEFAULT_OLLAMA_NUM_PREDICT
    )
    if not raw_predict.isdigit() or int(raw_predict) < 1:
        raise SystemExit(f"OLLAMA_NUM_PREDICT 는 1 이상의 정수: {raw_predict!r}")
    return {
        "think": _THINK_VALUES[raw_think],
        "num_ctx": int(raw_ctx),
        "num_predict": int(raw_predict),
    }


def make_llm(model_id: str | None = None, temperature: float = 0):
    """모델 식별자로 LangChain 채팅 모델을 만든다."""
    provider, _, model = resolve_model_id(model_id).partition(":")
    try:
        if provider == "openai":
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(model=model, temperature=temperature)
        if provider == "google":
            from langchain_google_genai import ChatGoogleGenerativeAI

            return ChatGoogleGenerativeAI(model=model, temperature=temperature)
        from langchain_ollama import ChatOllama

        host = os.environ.get("OLLAMA_HOST")
        settings = ollama_settings()
        # langchain-ollama 는 reasoning 을 Ollama 의 think 로,
        # num_ctx · num_predict 를 options 로 보낸다
        return ChatOllama(
            model=model,
            temperature=temperature,
            base_url=host,
            reasoning=settings["think"],
            num_ctx=settings["num_ctx"],
            num_predict=settings["num_predict"],
        )
    except ImportError as error:
        extra = "local" if provider == "ollama" else "cloud"
        message = f"{error.name} 가 없습니다. `uv sync --extra {extra}` 후 다시 실행"
        raise SystemExit(message) from error
