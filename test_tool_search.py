import asyncio
import json
import logging
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from agy_cli import AgyCLI
from agy_tools import (
    build_incremental_tool_prompt,
    build_tool_context_key,
    build_tool_prompt,
)
from message_adapter import MessageAdapter
from models import ChatCompletionRequest, Message, ToolDefinition
from session_manager import SessionManager
from test_agy_worker import FakeProcess
from tool_search import (
    ToolSearchError,
    expand_tool_search,
    resolve_tool_search_mode,
)


TOOL_SEARCH = {
    "type": "function",
    "function": {
        "name": "tool_search",
        "description": "Search deferred tools by query",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "max_results": {"type": "integer"},
            },
            "required": ["query"],
        },
    },
}

TOOL_A = {
    "type": "function",
    "defer_loading": True,
    "function": {
        "name": "sa_size",
        "description": "Measure surface area size",
        "parameters": {
            "type": "object",
            "properties": {"id": {"type": "string"}},
            "required": ["id"],
        },
    },
}

TOOL_B = {
    "type": "function",
    "defer_loading": True,
    "function": {
        "name": "sa_compute",
        "description": "Compute stress analysis",
        "parameters": {
            "type": "object",
            "properties": {"load": {"type": "number"}},
            "required": ["load"],
        },
    },
}

PLAIN_TOOL = {
    "type": "function",
    "function": {
        "name": "get_number",
        "description": "Return the test number",
        "parameters": {"type": "object", "properties": {}},
    },
}


def _tools(*raw):
    return [ToolDefinition.model_validate(item) for item in raw]


def _msgs(*raw):
    return [Message.model_validate(item) for item in raw]


# ---------------------------------------------------------------------------
# Unit tests: expansion & append-only ordering
# ---------------------------------------------------------------------------


def test_emulation_append_only_order_across_three_turns():
    tools = _tools(TOOL_SEARCH, TOOL_A, TOOL_B)

    # Turn 1: no references yet -> only non-deferred tool is loaded.
    turn1_msgs = _msgs({"role": "user", "content": "Measure part 7."})
    exp1 = expand_tool_search(tools, turn1_msgs, mode="emulate_inline")
    assert exp1.active is True
    assert [t.function.name for t in exp1.initial_tools] == ["tool_search"]
    assert [t.function.name for t in exp1.loaded_tools] == ["tool_search"]
    assert exp1.referenced_names == []

    # Turn 2: reference sa_size -> loaded_tools appends sa_size; message rewritten to string.
    turn2_msgs = _msgs(
        {"role": "user", "content": "Measure part 7."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "tool_search", "arguments": '{"query":"size"}'},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": [{"type": "tool_reference", "tool_name": "sa_size"}],
        },
    )
    exp2 = expand_tool_search(tools, turn2_msgs, mode="emulate_inline")
    assert [t.function.name for t in exp2.initial_tools] == ["tool_search"]
    assert [t.function.name for t in exp2.loaded_tools] == ["tool_search", "sa_size"]
    assert exp2.referenced_names == ["sa_size"]
    assert isinstance(exp2.messages[2].content, str)
    assert "Loaded tools: sa_size." in exp2.messages[2].content
    assert "<function>" in exp2.messages[2].content
    assert '"name":"sa_size"' in exp2.messages[2].content
    assert "defer_loading" not in exp2.messages[2].content
    assert "sa_compute" not in exp2.messages[2].content

    # Turn 3: reference sa_size again + sa_compute -> append-only order preserved, no duplicate schema.
    turn3_msgs = _msgs(
        *([m.model_dump(exclude_none=True) for m in turn2_msgs[:2]]),
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": [{"type": "tool_reference", "tool_name": "sa_size"}],
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {"name": "tool_search", "arguments": '{"query":"compute"}'},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_2",
            "content": [
                {"type": "text", "text": "Search complete."},
                {"type": "tool_reference", "tool_name": "sa_size"},
                {"type": "tool_reference", "tool_name": "sa_compute"},
            ],
        },
    )
    exp3 = expand_tool_search(tools, turn3_msgs, mode="emulate_inline")
    assert [t.function.name for t in exp3.initial_tools] == ["tool_search"]
    assert [t.function.name for t in exp3.loaded_tools] == [
        "tool_search",
        "sa_size",
        "sa_compute",
    ]
    assert exp3.referenced_names == ["sa_size", "sa_compute"]
    assert "Search complete." in exp3.messages[4].content
    assert "Loaded tools: sa_size, sa_compute." in exp3.messages[4].content
    assert '"name":"sa_compute"' in exp3.messages[4].content
    # sa_size schema was already emitted in turn 2, so turn 3 does not duplicate it.
    assert '"name":"sa_size"' not in exp3.messages[4].content


def test_emulate_append_rewrites_reference_to_plain_confirmation():
    tools = _tools(TOOL_SEARCH, TOOL_A, TOOL_B)
    msgs = _msgs(
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": [
                {"type": "tool_reference", "tool_name": "sa_compute"},
                {"type": "tool_reference", "tool_name": "sa_size"},
            ],
        }
    )
    exp = expand_tool_search(tools, msgs, mode="emulate_append")
    assert [t.function.name for t in exp.loaded_tools] == [
        "tool_search",
        "sa_compute",
        "sa_size",
    ]
    assert exp.messages[0].content == (
        "Loaded tools: sa_compute, sa_size. Their definitions are now in your tool list."
    )


def test_passthrough_when_unused_is_byte_identical():
    request = ChatCompletionRequest.model_validate(
        {
            "model": "agy-default",
            "tools": [PLAIN_TOOL],
            "tool_choice": "auto",
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "Call get_number."},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "get_number", "arguments": "{}"},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "42"},
            ],
        }
    )
    expansion = expand_tool_search(request.tools, request.messages, mode="emulate_inline")
    assert expansion.active is False
    assert expansion.initial_tools is request.tools
    assert expansion.loaded_tools is request.tools
    assert expansion.messages is request.messages

    base_conv, base_sys = MessageAdapter.messages_to_prompt(request.messages)
    exp_conv, exp_sys = MessageAdapter.messages_to_prompt(expansion.messages)
    assert exp_conv == base_conv
    assert exp_sys == base_sys
    assert build_tool_prompt(exp_conv, None, request, visible_tools=expansion.initial_tools) == (
        build_tool_prompt(base_conv, None, request)
    )
    assert build_incremental_tool_prompt(
        exp_conv, request, visible_tools=expansion.initial_tools
    ) == build_incremental_tool_prompt(base_conv, request)
    assert build_tool_context_key(
        exp_sys, request, visible_tools=expansion.initial_tools
    ) == build_tool_context_key(base_sys, request)


# ---------------------------------------------------------------------------
# Unit tests: validation errors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_value", ["true", "false", 1, 0, ["true"], {"enabled": True}])
def test_validation_rejects_non_boolean_defer_loading(bad_value):
    bad_tool = {**TOOL_A, "defer_loading": bad_value}
    with pytest.raises(ToolSearchError, match="defer_loading"):
        expand_tool_search(_tools(TOOL_SEARCH, bad_tool), _msgs({"role": "user", "content": "hi"}))


def test_validation_rejects_all_tools_deferred():
    with pytest.raises(ToolSearchError, match="defer_loading"):
        expand_tool_search(_tools(TOOL_A, TOOL_B), _msgs({"role": "user", "content": "hi"}))


def test_validation_rejects_reference_to_unknown_tool():
    msgs = _msgs(
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": [{"type": "tool_reference", "tool_name": "does_not_exist"}],
        }
    )
    with pytest.raises(ToolSearchError, match="does_not_exist"):
        expand_tool_search(_tools(TOOL_SEARCH, TOOL_A), msgs)


def test_validation_rejects_reference_to_non_deferred_tool():
    msgs = _msgs(
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": [{"type": "tool_reference", "tool_name": "tool_search"}],
        }
    )
    with pytest.raises(ToolSearchError, match="tool_search"):
        expand_tool_search(_tools(TOOL_SEARCH, TOOL_A), msgs)


@pytest.mark.parametrize("role", ["user", "assistant", "system"])
def test_validation_rejects_reference_outside_tool_role(role):
    msgs = _msgs(
        {
            "role": role,
            "content": [{"type": "tool_reference", "tool_name": "sa_size"}],
        }
    )
    with pytest.raises(ToolSearchError, match="role='tool'"):
        expand_tool_search(_tools(TOOL_SEARCH, TOOL_A), msgs)


def test_validation_rejects_unsupported_upstream_with_defer_loading_message():
    with pytest.raises(ToolSearchError, match="defer_loading"):
        expand_tool_search(
            _tools(TOOL_SEARCH, TOOL_A),
            _msgs({"role": "user", "content": "hi"}),
            mode="unsupported",
        )


def test_capability_resolution_respects_env_flag(monkeypatch):
    monkeypatch.delenv("TOOL_SEARCH_ENABLED", raising=False)
    assert resolve_tool_search_mode("agy", "agy-default") == "emulate_inline"
    assert resolve_tool_search_mode("claude", "sonnet") == "emulate_inline"
    assert resolve_tool_search_mode("unknown", "x") == "unsupported"

    monkeypatch.setenv("TOOL_SEARCH_ENABLED", "false")
    assert resolve_tool_search_mode("agy", "agy-default") == "unsupported"
    assert resolve_tool_search_mode("claude", "sonnet") == "unsupported"


# ---------------------------------------------------------------------------
# End-to-end tests against mock upstream
# ---------------------------------------------------------------------------


def test_e2e_tool_search_round_trip_preserves_worker_and_logs_cache_hits(monkeypatch, caplog):
    import main

    caplog.set_level(logging.INFO, logger="main")
    processes = []

    class ToolSearchFakeProcess(FakeProcess):
        def write(self, data):
            self.turns.append(json.loads(data))
            turn_num = len(self.turns)
            if turn_num == 1:
                output = {
                    "content": "",
                    "tool_calls": [{"name": "tool_search", "arguments": {"query": "size"}}],
                }
                usage = {
                    "prompt_tokens": 400,
                    "completion_tokens": 20,
                    "total_tokens": 420,
                    "prompt_tokens_details": {"cached_tokens": 0},
                }
            elif turn_num == 2:
                output = {
                    "content": "",
                    "tool_calls": [{"name": "sa_size", "arguments": {"id": "part-7"}}],
                }
                usage = {
                    "prompt_tokens": 480,
                    "completion_tokens": 18,
                    "total_tokens": 498,
                    "prompt_tokens_details": {"cached_tokens": 390},
                }
            else:
                output = {"content": "Surface area of part-7 is 42.5 cm2.", "tool_calls": []}
                usage = {
                    "prompt_tokens": 520,
                    "completion_tokens": 16,
                    "total_tokens": 536,
                    "prompt_tokens_details": {"cached_tokens": 470},
                }
            self.events.put_nowait(
                json.dumps(
                    {
                        "event": "result",
                        "result": {
                            "status": "SUCCESS",
                            "structured_output": output,
                            "usage": usage,
                        },
                    }
                ).encode()
                + b"\n"
            )

    async def spawn(*args, **kwargs):
        process = ToolSearchFakeProcess()
        processes.append(process)
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(main, "session_manager", SessionManager())
    monkeypatch.setattr(main, "claude_cli", AgyCLI(timeout=30000))
    monkeypatch.setattr(main.claude_cli, "verify_cli", AsyncMock(return_value=True))
    monkeypatch.setattr(main.claude_worker_cli, "verify_cli", AsyncMock(return_value=True))

    all_tools = [TOOL_SEARCH, TOOL_A, TOOL_B]
    with TestClient(main.app) as client:
        # Turn 1: client sends all tools, upstream sees ONLY tool_search.
        r1 = client.post(
            "/v1/chat/completions",
            headers={"X-Session-ID": "ts-e2e-1"},
            json={
                "model": "agy-default",
                "tools": all_tools,
                "messages": [
                    {"role": "system", "content": "You are a CAD assistant."},
                    {"role": "user", "content": "Measure part-7."},
                ],
            },
        )
        assert r1.status_code == 200, r1.text
        c1 = r1.json()["choices"][0]
        assert c1["finish_reason"] == "tool_calls"
        call1 = c1["message"]["tool_calls"][0]
        assert call1["function"]["name"] == "tool_search"

        # Turn 2: client returns tool_reference for sa_size; model calls sa_size directly.
        r2 = client.post(
            "/v1/chat/completions",
            headers={"X-Session-ID": "ts-e2e-1"},
            json={
                "model": "agy-default",
                "tools": all_tools,
                "messages": [
                    {"role": "system", "content": "You are a CAD assistant."},
                    {"role": "user", "content": "Measure part-7."},
                    c1["message"],
                    {
                        "role": "tool",
                        "tool_call_id": call1["id"],
                        "content": [{"type": "tool_reference", "tool_name": "sa_size"}],
                    },
                ],
            },
        )
        assert r2.status_code == 200, r2.text
        body2 = r2.json()
        c2 = body2["choices"][0]
        assert c2["finish_reason"] == "tool_calls"
        call2 = c2["message"]["tool_calls"][0]
        assert call2["function"]["name"] == "sa_size"
        assert json.loads(call2["function"]["arguments"]) == {"id": "part-7"}
        assert body2["usage"]["prompt_tokens_details"]["cached_tokens"] == 390

        # Turn 3: client returns sa_size execution result; worker is still reused.
        r3 = client.post(
            "/v1/chat/completions",
            headers={"X-Session-ID": "ts-e2e-1"},
            json={
                "model": "agy-default",
                "tools": all_tools,
                "messages": [
                    {"role": "system", "content": "You are a CAD assistant."},
                    {"role": "user", "content": "Measure part-7."},
                    c1["message"],
                    {
                        "role": "tool",
                        "tool_call_id": call1["id"],
                        "content": [{"type": "tool_reference", "tool_name": "sa_size"}],
                    },
                    c2["message"],
                    {"role": "tool", "tool_call_id": call2["id"], "content": "42.5 cm2"},
                ],
            },
        )
        assert r3.status_code == 200, r3.text
        assert r3.json()["choices"][0]["message"]["content"] == "Surface area of part-7 is 42.5 cm2."

    # Single persistent worker kept alive across all 3 turns (prefix cache survives).
    assert len(processes) == 1
    turn1_text = processes[0].turns[0]["message"]["content"]
    assert "tool_search" in turn1_text
    assert "sa_size" not in turn1_text
    assert "sa_compute" not in turn1_text

    turn2_text = processes[0].turns[1]["message"]["content"]
    assert "Loaded tools: sa_size." in turn2_text
    assert "<function>" in turn2_text
    assert '"name":"sa_size"' in turn2_text
    assert "sa_compute" not in turn2_text

    # Cached tokens logged for the second request after search.
    assert "cached_tokens=390" in caplog.text
    assert "tool_search=True" in caplog.text


def test_e2e_unreferenced_deferred_tool_call_is_rejected(monkeypatch):
    import main

    async def completion(**kwargs):
        yield {
            "type": "result",
            "structured_output": {
                "content": "",
                "tool_calls": [{"name": "sa_compute", "arguments": {"load": 10}}],
            },
        }

    monkeypatch.setattr(main.claude_cli, "run_completion", completion)
    monkeypatch.setattr(main.claude_cli, "verify_cli", AsyncMock(return_value=True))
    with TestClient(main.app) as client:
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "agy-default",
                "tools": [TOOL_SEARCH, TOOL_A, TOOL_B],
                "messages": [{"role": "user", "content": "Compute stress."}],
            },
        )
    assert resp.status_code == 502
    assert "not offered" in resp.text


def test_e2e_streaming_with_loaded_deferred_tool(monkeypatch):
    import main

    async def completion(**kwargs):
        yield {
            "type": "result",
            "structured_output": {
                "content": "",
                "tool_calls": [{"name": "sa_size", "arguments": {"id": "p1"}}],
            },
        }

    monkeypatch.setattr(main.claude_cli, "run_completion", completion)
    monkeypatch.setattr(main.claude_cli, "verify_cli", AsyncMock(return_value=True))
    with TestClient(main.app) as client:
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "agy-default",
                "stream": True,
                "tools": [TOOL_SEARCH, TOOL_A, TOOL_B],
                "messages": [
                    {"role": "user", "content": "Measure p1"},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "tool_search", "arguments": '{"query":"size"}'},
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call_1",
                        "content": [{"type": "tool_reference", "tool_name": "sa_size"}],
                    },
                ],
            },
        )
    assert resp.status_code == 200, resp.text
    assert '"finish_reason":"tool_calls"' in resp.text
    assert '"name":"sa_size"' in resp.text


@pytest.mark.parametrize(
    "payload,expected_substr",
    [
        (
            {
                "model": "agy-default",
                "tools": [TOOL_SEARCH, {**TOOL_A, "defer_loading": "yes"}],
                "messages": [{"role": "user", "content": "hi"}],
            },
            "defer_loading",
        ),
        (
            {
                "model": "agy-default",
                "tools": [TOOL_A, TOOL_B],
                "messages": [{"role": "user", "content": "hi"}],
            },
            "defer_loading",
        ),
        (
            {
                "model": "agy-default",
                "tools": [TOOL_SEARCH, TOOL_A],
                "messages": [
                    {
                        "role": "tool",
                        "tool_call_id": "call_1",
                        "content": [{"type": "tool_reference", "tool_name": "missing_tool"}],
                    }
                ],
            },
            "missing_tool",
        ),
        (
            {
                "model": "agy-default",
                "tools": [TOOL_SEARCH, TOOL_A],
                "messages": [
                    {
                        "role": "tool",
                        "tool_call_id": "call_1",
                        "content": [{"type": "tool_reference", "tool_name": "tool_search"}],
                    }
                ],
            },
            "tool_search",
        ),
        (
            {
                "model": "agy-default",
                "tools": [TOOL_SEARCH, TOOL_A],
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "tool_reference", "tool_name": "sa_size"}],
                    }
                ],
            },
            "defer_loading",
        ),
    ],
)
def test_http_400_validation_errors(monkeypatch, payload, expected_substr):
    import main

    monkeypatch.setattr(main.claude_cli, "verify_cli", AsyncMock(return_value=True))
    with TestClient(main.app) as client:
        resp = client.post("/v1/chat/completions", json=payload)
    assert resp.status_code == 400, resp.text
    assert expected_substr in resp.text


def test_http_400_when_tool_search_disabled(monkeypatch):
    import main

    monkeypatch.setenv("TOOL_SEARCH_ENABLED", "false")
    monkeypatch.setattr(main.claude_cli, "verify_cli", AsyncMock(return_value=True))
    with TestClient(main.app) as client:
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "agy-default",
                "tools": [TOOL_SEARCH, TOOL_A],
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
    assert resp.status_code == 400, resp.text
    assert "defer_loading" in resp.text
