"""Score ordered rounds of tool calls, with unordered calls within a round."""

import json
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from inspect_ai.model import ChatMessage, ChatMessageAssistant, ChatMessageTool
from inspect_ai.scorer import (
    CORRECT,
    INCORRECT,
    Score,
    Scorer,
    Target,
    accuracy,
    scorer,
    stderr,
)
from inspect_ai.solver import TaskState
from inspect_ai.tool import ToolCall


class InvalidTrace(ValueError):
    """The available transcript cannot establish the tool-call outcomes."""


@dataclass(frozen=True)
class Call:
    function: str
    arguments: str
    outcome: str


def _validate_json_value(value: Any) -> None:
    """Reject Python-only values that json.dumps would silently normalize."""
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise ValueError("JSON object keys must be strings.")
        for item in value.values():
            _validate_json_value(item)
    elif isinstance(value, list):
        for item in value:
            _validate_json_value(item)
    elif value is not None and not isinstance(value, (str, bool, int, float)):
        raise ValueError("Arguments must contain only JSON values.")


def _canonical(arguments: dict[str, Any]) -> str:
    _validate_json_value(arguments)
    return json.dumps(arguments, sort_keys=True, ensure_ascii=False, allow_nan=False)


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate target JSON key: {key}")
        result[key] = value
    return result


def _invalid_constant(value: str) -> Any:
    raise ValueError(f"Non-finite target JSON number: {value}")


_OUTCOMES = {
    "success",
    "parsing",
    "timeout",
    "unicode_decode",
    "permission",
    "file_not_found",
    "is_a_directory",
    "limit",
    "approval",
    "cancelled",
    "sandbox_unavailable",
    "unknown",
    "output_limit",
}


def parse_expected(target: str) -> list[Counter[Call]]:
    """Parse a single JSON object containing ordered, nonempty call rounds."""
    data = json.loads(
        target, object_pairs_hook=_object, parse_constant=_invalid_constant
    )
    if (
        not isinstance(data, dict)
        or set(data) != {"rounds"}
        or not isinstance(data["rounds"], list)
    ):
        raise ValueError(
            "Target must be a JSON object containing only a 'rounds' list."
        )

    rounds: list[Counter[Call]] = []
    for round_index, calls in enumerate(data["rounds"]):
        if not isinstance(calls, list) or not calls:
            raise ValueError(f"Target round {round_index + 1} must be a nonempty list.")
        expected: Counter[Call] = Counter()
        for call in calls:
            if (
                not isinstance(call, dict)
                or set(call) != {"function", "arguments", "outcome"}
                or not isinstance(call["function"], str)
                or not call["function"]
                or not isinstance(call["arguments"], dict)
                or not isinstance(call["outcome"], str)
                or call["outcome"] not in _OUTCOMES
            ):
                raise ValueError(
                    f"Invalid call specification in round {round_index + 1}."
                )
            expected[
                Call(call["function"], _canonical(call["arguments"]), call["outcome"])
            ] += 1
        rounds.append(expected)
    return rounds


def collect_rounds(messages: Sequence[ChatMessage]) -> list[Counter[Call]]:
    """Collect complete tool-call batches, joining results to calls by ID.

    A missing, duplicate, or unmatched result is an invalid trace, not a
    successful or failed attempt. A reported tool error is an observed outcome.
    """
    rounds: list[Counter[Call]] = []
    pending: dict[str, ToolCall] = {}
    seen: set[str] = set()
    completed: Counter[Call] = Counter()

    for message in messages:
        if isinstance(message, ChatMessageTool):
            call_id = message.tool_call_id
            if call_id is None or call_id not in pending:
                raise InvalidTrace("Tool result has no pending matching call ID.")
            call = pending.pop(call_id)
            if message.function is not None and message.function != call.function:
                raise InvalidTrace(
                    "Tool result names a different function than its call."
                )
            outcome = message.error.type if message.error is not None else "success"
            if call.parse_error and outcome == "success":
                raise InvalidTrace("A call with a parse error has a successful result.")
            try:
                arguments = _canonical(call.arguments)
            except (TypeError, ValueError, RecursionError) as exc:
                raise InvalidTrace(
                    "Call arguments cannot be represented as JSON."
                ) from exc
            completed[Call(call.function, arguments, outcome)] += 1
            if not pending:
                rounds.append(completed)
                completed = Counter()
            continue

        if pending:
            raise InvalidTrace(
                "Conversation advanced before all tool results were recorded."
            )
        if isinstance(message, ChatMessageAssistant):
            for call in message.tool_calls or []:
                if not call.id or call.id in seen:
                    raise InvalidTrace("Tool call IDs must be nonempty and unique.")
                if call.type != "function":
                    raise InvalidTrace("Custom tool calls are not supported.")
                seen.add(call.id)
                pending[call.id] = call

    if pending:
        raise InvalidTrace("Transcript ended before all tool results were recorded.")
    return rounds


def grade_trace(messages: Sequence[ChatMessage], target: str) -> Score:
    """Compare complete observed rounds with the target, exposing mismatches."""
    return _grade_expected(messages, parse_expected(target))


def _grade_expected(
    messages: Sequence[ChatMessage], expected: list[Counter[Call]]
) -> Score:
    try:
        observed = collect_rounds(messages)
    except InvalidTrace as exc:
        return Score.unscored(reason="invalid_tool_trace", explanation=str(exc))
    first_mismatch = next(
        (
            i + 1
            for i, (actual, wanted) in enumerate(zip(observed, expected, strict=False))
            if actual != wanted
        ),
        None,
    )
    if first_mismatch is None and len(observed) != len(expected):
        first_mismatch = min(len(observed), len(expected)) + 1
    metadata = {
        "expected_rounds": len(expected),
        "observed_rounds": len(observed),
        "expected_calls": sum(sum(r.values()) for r in expected),
        "observed_calls": sum(sum(r.values()) for r in observed),
        "observed_errors": sum(
            count
            for r in observed
            for call, count in r.items()
            if call.outcome != "success"
        ),
        "first_mismatch_round": first_mismatch,
    }
    if first_mismatch is None:
        return Score(
            value=CORRECT,
            explanation="All tool-call rounds matched.",
            metadata=metadata,
        )
    return Score(
        value=INCORRECT,
        reason="tool_trace_mismatch",
        explanation=f"Tool-call rounds first differ at round {first_mismatch}.",
        metadata=metadata,
    )


@scorer(metrics=[accuracy(), stderr()])
def tool_trace() -> Scorer:
    """Score an ordered sequence of tool-call batches from the full history.

    Calls within a single assistant message are matched as a multiset. The
    arguments are compared as canonical JSON, and the result outcome (success
    or Inspect error type) is required to match. Incomplete traces are unscored.
    """

    async def score(state: TaskState, target: Target) -> Score:
        if len(target) != 1:
            raise ValueError("tool_trace requires one JSON target per sample.")
        expected = parse_expected(target.text)
        if isinstance(state.input, list) and any(
            isinstance(m, (ChatMessageAssistant, ChatMessageTool)) for m in state.input
        ):
            return Score.unscored(
                reason="unsupported_input_history",
                explanation="Use a user/system-only input so demonstrations are not scored.",
            )
        return _grade_expected(state.messages, expected)

    return score
