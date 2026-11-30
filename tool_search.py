"""Tool search (deferred tool loading) validation, capability routing, and expansion.

Both backends in this wrapper (`agy` and `claude`) run persistent CLI workers in
stream-json mode with `--json-schema` structured tool output. Keeping the worker's
initial tool list fixed (non-deferred tools only) and expanding `tool_reference`
parts inline as `<function>{json}</function>` blocks in the rewritten tool result
lets the live CLI worker stay alive across turns so the upstream prompt cache for
the system prompt + initial tools prefix survives.
"""

from dataclasses import dataclass
import json
import os
from typing import Any, Dict, List, Optional

from models import Message, ToolDefinition


class ToolSearchError(ValueError):
    """Raised when a tool-search request is invalid or unsupported (HTTP 400)."""


# Per-backend capability table.
# - "emulate_inline": keep initial tools fixed on the persistent CLI worker and
#   expand referenced tool definitions inline in the rewritten tool message.
# - "emulate_append": expose non-deferred + referenced tools in append-only order
#   and rewrite tool_reference messages to plain confirmation strings.
# - "unsupported": reject requests using defer_loading / tool_reference with 400.
UPSTREAM_CAPABILITIES: Dict[str, str] = {
    "agy": "emulate_inline",
    "claude": "emulate_inline",
}


def is_tool_search_enabled() -> bool:
    return os.getenv("TOOL_SEARCH_ENABLED", "true").lower() in ("true", "1", "yes", "on")


def resolve_tool_search_mode(backend: str, model: str = "") -> str:
    """Return the tool-search serving mode for a backend/model pair."""
    if not is_tool_search_enabled():
        return "unsupported"
    return UPSTREAM_CAPABILITIES.get(backend, "unsupported")


def extract_tool_references(message: Message) -> List[Dict[str, Any]]:
    """Return any structured `tool_reference` content parts on a message."""
    if not message.raw_content_parts:
        return []
    return [
        part
        for part in message.raw_content_parts
        if isinstance(part, dict) and part.get("type") == "tool_reference"
    ]


def validate_tool_search_request(
    tools: Optional[List[ToolDefinition]],
    messages: List[Message],
    mode: str = "emulate_inline",
) -> bool:
    """Validate defer_loading and tool_reference usage.

    Returns True if tool search is active on this request, False if unused.
    Raises ToolSearchError (mapped to HTTP 400) on any invalid or unsupported usage.
    """
    tool_list = tools or []

    for tool in tool_list:
        if tool.defer_loading is not None and not isinstance(tool.defer_loading, bool):
            raise ToolSearchError(
                f"Invalid defer_loading on tool '{tool.function.name}': "
                "defer_loading must be a boolean."
            )

    has_deferred = any(tool.defer_loading is True for tool in tool_list)
    has_refs = any(extract_tool_references(msg) for msg in messages)

    if not has_deferred and not has_refs:
        return False

    if mode == "unsupported":
        raise ToolSearchError(
            "Tool search (defer_loading) is not supported or is disabled for this upstream."
        )

    if tool_list and all(tool.defer_loading is True for tool in tool_list):
        raise ToolSearchError(
            "Invalid tools: at least one tool must not have defer_loading=true."
        )

    tools_by_name = {tool.function.name: tool for tool in tool_list}

    for msg in messages:
        refs = extract_tool_references(msg)
        if not refs:
            continue
        if msg.role != "tool":
            raise ToolSearchError(
                f"Invalid tool_reference in role='{msg.role}' message: "
                "tool_reference parts are only allowed in role='tool' messages (defer_loading)."
            )
        for ref in refs:
            name = ref.get("tool_name")
            if not isinstance(name, str) or not name.strip():
                raise ToolSearchError(
                    "Invalid tool_reference part: 'tool_name' must be a non-empty string "
                    "(defer_loading)."
                )
            target = tools_by_name.get(name)
            if target is None:
                raise ToolSearchError(
                    f"Unknown tool_reference target '{name}': "
                    "tool is not declared in request tools (defer_loading)."
                )
            if target.defer_loading is not True:
                raise ToolSearchError(
                    f"Invalid tool_reference target '{name}': "
                    "referenced tool must have defer_loading=true."
                )

    return True


@dataclass
class ToolSearchExpansion:
    """Result of expanding deferred tools and tool_reference messages."""

    active: bool
    mode: str
    initial_tools: Optional[List[ToolDefinition]]
    loaded_tools: Optional[List[ToolDefinition]]
    messages: List[Message]
    referenced_names: List[str]


def _strip_defer_loading(tool: ToolDefinition) -> ToolDefinition:
    return tool.model_copy(update={"defer_loading": None})


def _non_reference_text_parts(raw_parts: List[Any]) -> List[str]:
    parts: List[str] = []
    for part in raw_parts:
        if isinstance(part, dict) and part.get("type") == "tool_reference":
            continue
        if isinstance(part, str):
            if part:
                parts.append(part)
        elif isinstance(part, dict) and part.get("type") == "text":
            text = part.get("text", "")
            if text:
                parts.append(text)
        else:
            parts.append(json.dumps(part))
    return parts


def expand_tool_search(
    tools: Optional[List[ToolDefinition]],
    messages: List[Message],
    mode: str = "emulate_inline",
) -> ToolSearchExpansion:
    """Validate and expand deferred tools and tool_reference messages.

    When tool search is unused, returns the original tools and messages untouched
    so upstream payloads are byte-for-byte identical.
    """
    active = validate_tool_search_request(tools, messages, mode=mode)
    if not active:
        return ToolSearchExpansion(
            active=False,
            mode=mode,
            initial_tools=tools,
            loaded_tools=tools,
            messages=messages,
            referenced_names=[],
        )

    tool_list = tools or []
    tools_by_name = {tool.function.name: tool for tool in tool_list}
    initial_tools = [
        _strip_defer_loading(tool)
        for tool in tool_list
        if tool.defer_loading is not True
    ]

    seen_refs: Dict[str, ToolDefinition] = {}
    expanded_messages: List[Message] = []

    for msg in messages:
        refs = extract_tool_references(msg)
        if not refs:
            expanded_messages.append(msg)
            continue

        all_ref_names: List[str] = []
        newly_loaded: List[ToolDefinition] = []
        for ref in refs:
            name = ref["tool_name"]
            if name not in all_ref_names:
                all_ref_names.append(name)
            if name not in seen_refs:
                clean_tool = _strip_defer_loading(tools_by_name[name])
                seen_refs[name] = clean_tool
                newly_loaded.append(clean_tool)

        lines = _non_reference_text_parts(msg.raw_content_parts or [])
        if mode == "emulate_inline":
            lines.append(
                f"Loaded tools: {', '.join(all_ref_names)}. "
                "Request them through tool_calls like the other program tools."
            )
            for tool in newly_loaded:
                serialized = json.dumps(
                    tool.model_dump(exclude_none=True), separators=(",", ":")
                )
                lines.append(f"<function>{serialized}</function>")
        else:
            lines.append(
                f"Loaded tools: {', '.join(all_ref_names)}. "
                "Their definitions are now in your tool list."
            )

        rewritten = "\n".join(lines)
        expanded_messages.append(
            msg.model_copy(update={"content": rewritten, "raw_content_parts": None})
        )

    # Append-only order: non-deferred in request order, then referenced in order first referenced.
    loaded_tools = initial_tools + list(seen_refs.values())
    return ToolSearchExpansion(
        active=True,
        mode=mode,
        initial_tools=initial_tools,
        loaded_tools=loaded_tools,
        messages=expanded_messages,
        referenced_names=list(seen_refs.keys()),
    )
