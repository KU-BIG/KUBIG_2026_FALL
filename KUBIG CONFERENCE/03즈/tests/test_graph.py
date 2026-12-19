"""agent/graph.py 테스트. 실제 LLM·MCP 없이 돈다.

모델은 정해 둔 AIMessage 를 순서대로 돌려주는 가짜이고, 도구는 tools/server.py 의 HANDLERS 를
직접 부른다. 도구 이름은 코드에 쓰지 않고 tools.json 에서 조건으로 골라 쓴다.
"""

from __future__ import annotations

import asyncio
import json
import re

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool
from pydantic import Field

from agent.graph import (
    _is_question,
    build_graph,
    load_tool_specs,
    model_tool_schemas,
    normalize_tool_result,
    read_only_paths,
)
from agent.llm import tool_bind_options
from agent.prompts import DOMAIN_LABELS, ERROR_MESSAGES
from sim.state import VehicleState, err
from tools.server import HANDLERS

SPECS = load_tool_specs()
POWER = "Vehicle.LowVoltageSystemState"
SPEED = "Vehicle.Speed"


def pick(predicate) -> str:
    """조건에 맞는 첫 도구 이름."""
    return next(name for name, spec in SPECS.items() if predicate(spec))


def required_rule(name: str) -> tuple[str, dict]:
    """도구의 첫 required 인자 이름과 그 스키마."""
    parameters = SPECS[name]["parameters"]
    arg = parameters["required"][0]
    return arg, parameters["properties"][arg]


def has_required(kind: str):
    def check(spec: dict) -> bool:
        required = spec["parameters"]["required"]
        return bool(required) and spec["parameters"]["properties"][required[0]].get("type") == kind

    return check


# 숫자 범위가 있는 설정 도구 (정상 실행, 인자 누락, 범위 밖)
RANGE_TOOL = pick(
    lambda s: (
        has_required("integer")(s) and s["precondition"] == ["power_on"] and "{" not in s["vss"]
    )
)
# 주행 속도 제한이 걸린 도구
SPEED_TOOL = pick(lambda s: any(p.startswith("speed_below_") for p in s["precondition"]))
SPEED_LIMIT = next(
    int(m.group(1))
    for p in SPECS[SPEED_TOOL]["precondition"]
    if (m := re.match(r"speed_below_(\d+)", p))
)
# 시동이 켜져 있어야 하는 공조 on/off 도구
POWER_TOOL = pick(
    lambda s: (
        s["domain"] == "hvac" and has_required("boolean")(s) and "power_on" in s["precondition"]
    )
)
# 필수 인자 하나가 허용값(enum) 문자열인 도구 (대소문자만 다른 값)
ENUM_TOOL = pick(
    lambda s: (
        len(s["parameters"]["required"]) == 1
        and s["precondition"] == ["power_on"]
        and "enum" in s["parameters"]["properties"][s["parameters"]["required"][0]]
    )
)


class ScriptedChatModel(FakeMessagesListChatModel):
    """responses 를 순서대로 돌려준다. 받은 메시지는 seen 에 남긴다."""

    seen: list = Field(default_factory=list)
    bound: list = Field(default_factory=list)
    bind_options: dict = Field(default_factory=dict)

    def bind_tools(self, tools, **kwargs):
        self.bound.extend(tools)
        self.bind_options.update(kwargs)
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def tool_call(name: str, args: dict, call_id: str = "call_1") -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": call_id}])


def make_tools(
    state: VehicleState, calls: list, overrides: dict | None = None
) -> list[StructuredTool]:
    """tools.json 의 도구마다 HANDLERS 를 직접 부르는 가짜 도구. 호출 기록은 calls 에."""

    def make(name: str, spec: dict) -> StructuredTool:
        def run(**kwargs):
            calls.append((name, kwargs))
            if overrides and name in overrides:
                return overrides[name]
            return HANDLERS[name](state, **kwargs)

        return StructuredTool.from_function(
            func=run,
            name=name,
            description=spec["description"],
            args_schema=spec["parameters"],
            infer_schema=False,
        )

    return [make(name, spec) for name, spec in SPECS.items()]


class Harness:
    def __init__(self, responses: list[AIMessage], tool_overrides: dict | None = None):
        self.state = VehicleState()
        self.calls: list = []
        self.model = ScriptedChatModel(responses=responses)
        self.graph = build_graph(self.model, make_tools(self.state, self.calls, tool_overrides))

    def say(self, utterance: str, thread: str = "t1") -> dict:
        return asyncio.run(
            self.graph.ainvoke(
                {"messages": [HumanMessage(utterance)], "vehicle_state": self.state.snapshot()},
                {"configurable": {"thread_id": thread}},
            )
        )


def test_executes_valid_call_and_changes_state():
    arg, rule = required_rule(RANGE_TOOL)
    harness = Harness([tool_call(RANGE_TOOL, {arg: rule["maximum"]})])
    path = SPECS[RANGE_TOOL]["vss"]

    result = harness.say("끝까지 올려")

    assert result["trace"] == {
        "selected_tool": RANGE_TOOL,
        "executed_tool": RANGE_TOOL,
        "outcome": "executed",
        "code": None,
    }
    assert result["tool_result"]["state_after"] == {path: rule["maximum"]}
    assert harness.state.get(path) == rule["maximum"]
    assert result["final_answer"].startswith(DOMAIN_LABELS[SPECS[RANGE_TOOL]["domain"]])
    assert str(rule["maximum"]) in result["final_answer"]
    assert harness.calls == [(RANGE_TOOL, {arg: rule["maximum"]})]


def test_missing_required_argument_asks_with_ask_prompt():
    arg, _ = required_rule(RANGE_TOOL)
    harness = Harness([tool_call(RANGE_TOOL, {})])

    result = harness.say("그거 좀 바꿔줘")

    assert result["ask"] == SPECS[RANGE_TOOL]["ask_prompt"][arg]
    assert result["final_answer"] == result["ask"]
    assert result["trace"]["outcome"] == "asked"
    assert result["trace"]["code"] == "missing_arg"
    assert result["trace"]["executed_tool"] is None
    assert harness.calls == []


def test_out_of_range_value_is_refused():
    arg, rule = required_rule(RANGE_TOOL)
    harness = Harness([tool_call(RANGE_TOOL, {arg: rule["maximum"] + 1})])

    result = harness.say("엄청 크게")

    assert result["tool_result"]["code"] == "out_of_range"
    assert result["trace"]["outcome"] == "refused"
    assert result["final_answer"] == ERROR_MESSAGES["out_of_range"]
    assert harness.calls == []


def test_speed_limited_tool_is_refused_while_driving():
    arg, rule = required_rule(SPEED_TOOL)
    harness = Harness([tool_call(SPEED_TOOL, {arg: rule["maximum"]})])
    harness.state.set(SPEED, SPEED_LIMIT + 20)

    result = harness.say("창문 열어")

    assert result["trace"] == {
        "selected_tool": SPEED_TOOL,
        "executed_tool": None,
        "outcome": "refused",
        "code": "unsafe_while_driving",
    }
    assert result["final_answer"] == ERROR_MESSAGES["unsafe_while_driving"]
    assert harness.calls == []


def test_power_off_is_refused_with_engine_off():
    arg, _ = required_rule(POWER_TOOL)
    harness = Harness([tool_call(POWER_TOOL, {arg: True})])
    harness.state.set(POWER, "OFF")

    result = harness.say("에어컨 켜")

    assert result["tool_result"]["code"] == "engine_off"
    assert result["trace"]["outcome"] == "refused"
    assert result["trace"]["executed_tool"] is None
    assert harness.calls == []


@pytest.mark.parametrize("missing", [{}, None])
def test_precondition_is_checked_before_missing_arguments(missing):
    """어차피 실행할 수 없는 요청은 값이 빠져 있어도 되묻지 않고 바로 거절한다."""
    speed_arg, _ = required_rule(SPEED_TOOL)
    power_arg, _ = required_rule(POWER_TOOL)
    speed_args = {} if missing is None else {speed_arg: None}
    power_args = {} if missing is None else {power_arg: None}
    harness = Harness([tool_call(SPEED_TOOL, speed_args), tool_call(POWER_TOOL, power_args)])

    harness.state.set(SPEED, SPEED_LIMIT + 20)
    driving = harness.say("창문 내려", thread="a")
    harness.state.set(SPEED, 0)
    harness.state.set(POWER, "OFF")
    off = harness.say("에어컨", thread="b")

    assert driving["trace"] == {
        "selected_tool": SPEED_TOOL,
        "executed_tool": None,
        "outcome": "refused",
        "code": "unsafe_while_driving",
    }
    assert driving["ask"] is None
    assert driving["final_answer"] == ERROR_MESSAGES["unsafe_while_driving"]
    assert (off["trace"]["outcome"], off["trace"]["code"]) == ("refused", "engine_off")
    assert off["ask"] is None
    assert harness.calls == []


def test_missing_argument_is_asked_once_the_precondition_holds():
    """같은 요청도 실행 조건이 맞으면 지금까지처럼 되묻는다."""
    arg, _ = required_rule(SPEED_TOOL)
    harness = Harness([tool_call(SPEED_TOOL, {arg: None})])
    harness.state.set(SPEED, SPEED_LIMIT - 1)

    result = harness.say("창문 내려")

    assert (result["trace"]["outcome"], result["trace"]["code"]) == ("asked", "missing_arg")
    assert result["ask"] == SPECS[SPEED_TOOL]["ask_prompt"][arg]


def test_precondition_is_reported_before_a_bad_value():
    """값이 범위 밖이면서 실행 조건도 안 맞으면 실행 조건 쪽 코드로 거절한다."""
    arg, rule = required_rule(RANGE_TOOL)
    harness = Harness([tool_call(RANGE_TOOL, {arg: rule["maximum"] + 1})])
    harness.state.set(POWER, "OFF")

    result = harness.say("엄청 크게")

    assert (result["trace"]["outcome"], result["trace"]["code"]) == ("refused", "engine_off")


def test_unknown_tool_is_reported_before_the_precondition():
    harness = Harness([tool_call("no_such_tool", {})])
    harness.state.set(POWER, "OFF")

    assert harness.say("뭔가 해줘")["trace"]["code"] == "unknown_tool"


# 인자 없이 여러 값을 한 번에 읽는 조회 도구
READ_TOOLS = [
    name
    for name, spec in SPECS.items()
    if isinstance(spec["vss"], dict) and not spec["parameters"]["properties"]
]


@pytest.mark.parametrize("name", READ_TOOLS)
def test_read_tool_without_arguments_answers_with_every_value(name: str):
    paths = list(SPECS[name]["vss"].values())
    harness = Harness([tool_call(name, {})])

    result = harness.say("그거 알려줘")

    assert result["trace"]["outcome"] == "executed"
    assert harness.calls == [(name, {})]
    assert result["tool_result"]["state_after"] == {path: harness.state.get(path) for path in paths}
    assert len(paths) > 1
    for path in paths:  # 응답 문장에 읽은 값이 모두 들어간다
        assert f"{path.rsplit('.', 1)[-1]} {harness.state.get(path)}" in result["final_answer"]


@pytest.mark.parametrize("name", READ_TOOLS)
def test_read_tool_refuses_an_argument_it_no_longer_takes(name: str):
    harness = Harness([tool_call(name, {"field": next(iter(SPECS[name]["vss"]))})])

    result = harness.say("그거 알려줘")

    assert (result["trace"]["outcome"], result["trace"]["code"]) == ("refused", "out_of_range")
    assert harness.calls == []


def test_read_only_paths_are_the_signals_only_read_tools_use():
    specs = {
        "get_thing": {"name": "get_thing", "vss": {"a": "Car.Info.A", "b": "Car.Zone.Front.B"}},
        "set_b": {"name": "set_b", "vss": "Car.Zone.{zone}.B"},  # 설정 도구도 쓰는 신호
        "set_c": {"name": "set_c", "vss": {"x": "Car.C.X"}},
        "set_nothing": {"name": "set_nothing", "vss": None},
    }

    assert read_only_paths(specs) == {"Car.Info.A"}


def test_prompt_state_leaves_out_signals_only_read_tools_use():
    harness = Harness([AIMessage("네.")])
    hidden = read_only_paths(SPECS)
    read_paths = {path for name in READ_TOOLS for path in SPECS[name]["vss"].values()}
    assert hidden and hidden <= read_paths

    harness.say("안녕")

    prompt = harness.model.seen[0][0].content
    state = harness.state.snapshot()
    for key, value in state.items():
        assert (f'"{key}"' in prompt) == (key not in hidden), key
        if key in hidden and isinstance(value, str):
            assert value not in prompt  # 값도 보이지 않는다
    # 실행 조건에 쓰는 신호와 설정 도구가 쓰는 신호는 그대로 보인다
    assert f'"{POWER}"' in prompt and f'"{SPEED}"' in prompt
    assert f'"{SPECS[RANGE_TOOL]["vss"]}"' in prompt


def test_read_tool_is_still_refused_by_its_precondition():
    """프롬프트에서 뺀 신호도 검증과 실행에는 전체 상태를 쓴다."""
    name = next(name for name in READ_TOOLS if "power_on" in SPECS[name]["precondition"])
    harness = Harness([tool_call(name, {})])
    harness.state.set(POWER, "OFF")

    result = harness.say("그거 알려줘")

    assert (result["trace"]["outcome"], result["trace"]["code"]) == ("refused", "engine_off")
    assert harness.calls == []
    assert set(result["vehicle_state"]) == set(harness.state.snapshot())  # 상태 자체는 그대로


def test_no_tool_call_answers_without_tools():
    harness = Harness([AIMessage("오늘 날씨 좋네요.")])

    result = harness.say("오늘 날씨 좋다")

    assert result["tool_call"] is None
    assert result["trace"] == {
        "selected_tool": None,
        "executed_tool": None,
        "outcome": "no_tool",
        "code": None,
    }
    assert result["final_answer"] == "오늘 날씨 좋네요."
    assert harness.calls == []


def test_question_without_tool_call_counts_as_asked():
    harness = Harness([AIMessage("창문을 열까요, 닫을까요?")])

    result = harness.say("창문")

    assert result["tool_call"] is None
    assert result["ask"] == "창문을 열까요, 닫을까요?"
    assert result["final_answer"] == result["ask"]
    assert result["trace"] == {
        "selected_tool": None,
        "executed_tool": None,
        "outcome": "asked",
        "code": None,
    }


def test_model_may_pass_null_for_required_arguments():
    harness = Harness([AIMessage("네.")])
    shown = {schema["function"]["name"]: schema["function"] for schema in harness.model.bound}

    assert set(shown) == set(SPECS)
    for name, function in shown.items():
        assert function["description"] == SPECS[name]["description"]
        for required in SPECS[name]["parameters"]["required"]:
            prop = function["parameters"]["properties"][required]
            assert "null" in prop["type"]
            assert "enum" not in prop or None in prop["enum"]
            assert prop["description"].startswith("Required")
            # 검증 기준인 tools.json 은 null 을 허용하지 않는 그대로다
            assert SPECS[name]["parameters"]["properties"][required]["type"] != prop["type"]


def test_null_for_required_argument_asks():
    arg, _ = required_rule(RANGE_TOOL)
    harness = Harness([tool_call(RANGE_TOOL, {arg: None})])

    result = harness.say("그거 좀 바꿔줘")

    assert result["ask"] == SPECS[RANGE_TOOL]["ask_prompt"][arg]
    assert result["trace"]["outcome"] == "asked"
    assert harness.calls == []


@pytest.mark.parametrize("reply", ["어디로 안내할까요?", "목적지를 말씀해 주세요. (예: 집, 회사)"])
def test_text_that_asks_the_user_counts_as_asked(reply: str):
    harness = Harness([AIMessage(reply)])

    assert harness.say("길 안내")["trace"]["outcome"] == "asked"


@pytest.mark.parametrize(
    "reply",
    [
        # 물음표
        "몇 도로 맞출까요?",
        "어느 쪽을 말씀하시는 건가요？",
        "지금은 꺼져 있습니다. 켜 드릴까요?",
        # 물음표 없이 값을 청하는 문장 ("주세요" 와 그 활용형)
        "원하시는 값을 알려주시면 그대로 설정해 드리겠습니다.",
        "바꾸려면 세기를 알려주셔야 합니다.",
        "어느 좌석인지 말씀해 주십시오.",
        "원하시는 곳을 골라 주시겠어요",
        "목적지를 입력해 주시기 바랍니다.",
        # 끝인사가 붙어도 앞 문장이 되묻기면 되묻기다
        "몇 도로 맞출까요? 다른 도움이 필요하시면 말씀해 주세요.",
        # 다른 것을 고르라는 되묻기는 끝인사가 아니다
        "지금은 라디오입니다. 다른 소스로 바꾸려면 어떤 소스인지 말씀해 주세요.",
        "켜거나 또는 끌지 말씀해 주세요.",
        "온도를 더 올릴까요?",
    ],
)
def test_asking_sentences_are_questions(reply: str):
    assert _is_question(reply)


@pytest.mark.parametrize(
    "reply",
    [
        "그 기능은 지원하지 않습니다.",
        "네, 좋은 하루 보내세요!",
        # 값을 받지 못했다고 말할 뿐 청하지 않는다
        "이름을 알려주시지 않아 설정할 수 없습니다.",
        # 못 한다고 답한 뒤의 끝인사
        "죄송하지만 그 기능은 없습니다. 다른 도움이 필요하신가요?",
        "그건 제가 할 수 없는 일이에요. 더 도와드릴 일이 있을까요?",
        "지원하지 않는 기능입니다. 다른 요청이 있으시면 말씀해 주세요.",
        "확인할 수 없습니다. 추가로 궁금한 점이 있으신가요?",
        "알 수 없습니다.\n또 필요한 것이 있으면 알려주세요.",
    ],
)
def test_refusals_and_closing_offers_are_not_questions(reply: str):
    assert not _is_question(reply)


def test_closing_offer_after_a_refusal_is_recorded_as_no_tool():
    harness = Harness([AIMessage("죄송하지만 그 기능은 없습니다. 다른 도움이 필요하신가요?")])

    result = harness.say("노래 좋다")

    assert (result["trace"]["outcome"], result["ask"]) == ("no_tool", None)


def test_value_request_without_a_question_mark_is_recorded_as_asked():
    reply = "원하시는 값을 알려주시면 그대로 설정해 드리겠습니다."
    harness = Harness([AIMessage(reply)])

    result = harness.say("그거 좀 바꿔줘")

    assert (result["trace"]["outcome"], result["ask"]) == ("asked", reply)
    assert harness.calls == []


def test_enum_value_in_another_case_runs_with_the_canonical_value():
    arg, rule = required_rule(ENUM_TOOL)
    option = rule["enum"][0]
    written = option.swapcase()
    assert written not in rule["enum"]
    harness = Harness([tool_call(ENUM_TOOL, {arg: written}), AIMessage("네.")])

    result = harness.say("그거 해줘")

    assert result["trace"]["outcome"] == "executed"
    assert harness.calls == [(ENUM_TOOL, {arg: option})]  # 정식 값으로 실행
    assert result["tool_call"]["args"] == {arg: option}
    # 모델이 낸 값과 바꾼 값을 둘 다 남긴다
    assert result["corrected_args"] == [{"arg": arg, "from": written, "to": option}]
    assert result["tool_calls"] == [{"name": ENUM_TOOL, "args": {arg: written}}]
    assert harness.say("고마워")["corrected_args"] == []  # 앞 턴의 기록이 남지 않는다


def test_exact_enum_value_is_not_recorded_as_corrected():
    arg, rule = required_rule(ENUM_TOOL)
    harness = Harness([tool_call(ENUM_TOOL, {arg: rule["enum"][0]})])

    result = harness.say("그거 해줘")

    assert (result["trace"]["outcome"], result["corrected_args"]) == ("executed", [])


def test_enum_value_that_differs_by_more_than_case_is_still_refused():
    arg, rule = required_rule(ENUM_TOOL)
    harness = Harness([tool_call(ENUM_TOOL, {arg: rule["enum"][0].swapcase() + "s"})])

    result = harness.say("그거 해줘")

    assert (result["trace"]["outcome"], result["trace"]["code"]) == ("refused", "out_of_range")
    assert result["corrected_args"] == []
    assert harness.calls == []


@pytest.mark.parametrize(
    "written", ["{name}{{{arg}:null}}", '{name}({{"{arg}": 3}})', "{name} {{}}"]
)
def test_tool_call_written_as_text_is_marked_and_not_run(written: str):
    arg, _ = required_rule(RANGE_TOOL)
    harness = Harness([AIMessage(written.format(name=RANGE_TOOL, arg=arg)), AIMessage("네.")])

    result = harness.say("그거 좀 바꿔줘")

    assert result["text_tool_call"] == RANGE_TOOL
    assert (result["tool_call"], result["trace"]["outcome"]) == (None, "no_tool")
    assert harness.calls == []
    assert harness.say("고마워")["text_tool_call"] is None  # 앞 턴의 기록이 남지 않는다


def test_plain_text_that_mentions_a_tool_name_is_not_a_written_tool_call():
    harness = Harness([AIMessage(f"{RANGE_TOOL} 도구로는 할 수 없는 일입니다.")])

    assert harness.say("그거 좀")["text_tool_call"] is None


def test_answer_after_ask_runs_the_same_tool_in_same_thread():
    arg, rule = required_rule(RANGE_TOOL)
    harness = Harness(
        [
            tool_call(RANGE_TOOL, {}, "call_1"),
            tool_call(RANGE_TOOL, {arg: rule["minimum"]}, "call_2"),
        ]
    )

    first = harness.say("그거 좀 바꿔줘")
    second = harness.say("제일 작게")

    assert first["trace"]["outcome"] == "asked"
    assert second["trace"]["outcome"] == "executed"
    assert second["trace"]["executed_tool"] == RANGE_TOOL
    assert second["ask"] is None
    assert harness.state.get(SPECS[RANGE_TOOL]["vss"]) == rule["minimum"]
    # 두 번째 호출에서 모델은 첫 턴의 도구 호출과 되묻는 문장을 본다
    history = harness.model.seen[1]
    assert [m.content for m in history if isinstance(m, HumanMessage)] == [
        "그거 좀 바꿔줘",
        "제일 작게",
    ]
    assert any(isinstance(m, AIMessage) and m.content == first["ask"] for m in history)
    assert any(isinstance(m, ToolMessage) for m in history)
    assert len(second["messages"]) == 8  # 턴마다 발화, 도구 호출, 도구 결과, 최종 답


def test_other_thread_does_not_share_history():
    arg, rule = required_rule(RANGE_TOOL)
    harness = Harness([tool_call(RANGE_TOOL, {}), tool_call(RANGE_TOOL, {arg: rule["minimum"]})])

    harness.say("그거 좀 바꿔줘", thread="a")
    harness.say("제일 작게", thread="b")

    assert [m.content for m in harness.model.seen[1] if isinstance(m, HumanMessage)] == [
        "제일 작게"
    ]


def test_error_from_inside_tool_is_refused():
    """검증은 통과했지만 도구 함수가 막은 경우 (주행 중 잠금 해제 같은 것)."""
    arg, rule = required_rule(RANGE_TOOL)
    blocked = json.dumps(err("unsafe_while_driving", "blocked inside tool"))
    harness = Harness(
        [tool_call(RANGE_TOOL, {arg: rule["maximum"]})], tool_overrides={RANGE_TOOL: blocked}
    )

    result = harness.say("끝까지 올려")

    assert harness.calls == [(RANGE_TOOL, {arg: rule["maximum"]})]
    assert result["trace"] == {
        "selected_tool": RANGE_TOOL,
        "executed_tool": None,
        "outcome": "refused",
        "code": "unsafe_while_driving",
    }
    assert result["final_answer"] == ERROR_MESSAGES["unsafe_while_driving"]


def test_unknown_tool_name_is_refused():
    harness = Harness([tool_call("no_such_tool_in_tools_json", {})])

    result = harness.say("자동 주차해줘")

    assert result["tool_result"]["code"] == "unknown_tool"
    assert result["trace"]["outcome"] == "refused"
    assert harness.calls == []


def test_only_first_tool_call_is_used():
    arg, rule = required_rule(RANGE_TOOL)
    power_arg, _ = required_rule(POWER_TOOL)
    both = AIMessage(
        "",
        tool_calls=[
            {"name": RANGE_TOOL, "args": {arg: rule["maximum"]}, "id": "call_1"},
            {"name": POWER_TOOL, "args": {power_arg: True}, "id": "call_2"},
        ],
    )
    harness = Harness([both])

    result = harness.say("둘 다 해줘")

    assert result["trace"]["executed_tool"] == RANGE_TOOL
    assert [name for name, _ in harness.calls] == [RANGE_TOOL]
    # 실행은 첫 번째만 하지만 모델이 낸 호출은 전부 기록에 남는다
    assert result["tool_calls"] == [
        {"name": RANGE_TOOL, "args": {arg: rule["maximum"]}},
        {"name": POWER_TOOL, "args": {power_arg: True}},
    ]


class OpenAILikeModel(ScriptedChatModel):
    """langchain_openai 의 모델인 것처럼 보이는 가짜. 설치 여부와 관계없이 분기를 확인한다."""


OpenAILikeModel.__module__ = "langchain_openai.chat_models.base"


def test_openai_models_are_bound_to_call_one_tool_at_a_time():
    arg, rule = required_rule(RANGE_TOOL)
    model = OpenAILikeModel(responses=[tool_call(RANGE_TOOL, {arg: rule["maximum"]})])

    build_graph(model, make_tools(VehicleState(), []))

    assert tool_bind_options(model) == {"parallel_tool_calls": False}
    assert model.bind_options == {"parallel_tool_calls": False}


def test_other_models_are_bound_without_extra_options():
    """한 번에 하나만 부르는 설정이 없는 쪽은 그대로 붙이고, 첫 번째 호출만 쓴다."""
    harness = Harness([AIMessage("네.")])

    assert tool_bind_options(harness.model) == {}
    assert harness.model.bind_options == {}


def test_installed_langchain_openai_accepts_the_option():
    chat_models = pytest.importorskip("langchain_openai")
    llm = chat_models.ChatOpenAI(model="gpt-4o-mini", api_key="test-key")
    schemas = model_tool_schemas(make_tools(VehicleState(), []), SPECS)

    bound = llm.bind_tools(schemas, **tool_bind_options(llm))

    assert tool_bind_options(llm) == {"parallel_tool_calls": False}
    assert bound.kwargs["parallel_tool_calls"] is False
    assert len(bound.kwargs["tools"]) == len(SPECS)


def test_tool_calls_are_recorded_every_turn():
    arg, rule = required_rule(RANGE_TOOL)
    harness = Harness([tool_call(RANGE_TOOL, {arg: rule["maximum"]}), AIMessage("네.")])

    assert harness.say("끝까지")["tool_calls"] == [
        {"name": RANGE_TOOL, "args": {arg: rule["maximum"]}}
    ]
    assert harness.say("고마워")["tool_calls"] == []  # 앞 턴의 기록이 남지 않는다


@pytest.mark.parametrize("wrap", ["dict", "json", "tool_message", "blocks"])
def test_normalize_tool_result_accepts_every_shape(wrap: str):
    payload = {"status": "ok", "code": None, "state_after": {SPEED: 0}}
    text = json.dumps(payload)
    raw = {
        "dict": payload,
        "json": text,
        "tool_message": ToolMessage(text, tool_call_id="call_1"),
        "blocks": [{"type": "text", "text": text}],
    }[wrap]

    result = normalize_tool_result(raw)

    assert (result["status"], result["code"], result["state_after"]) == ("ok", None, {SPEED: 0})


def test_normalize_tool_result_rejects_garbage():
    assert normalize_tool_result("not json")["status"] == "error"
    assert normalize_tool_result({"unexpected": 1})["status"] == "error"
