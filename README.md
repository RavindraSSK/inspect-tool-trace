# Inspect Tool Trace

A deterministic scorer for tool-call trajectories in [Inspect AI](https://github.com/UKGovernmentBEIS/inspect_ai). It scores the ordered rounds of function calls and checks their arguments and execution outcomes. No judge model or external service is required.

## Why use this scorer?

An agent can report success after making a wrong tool call, or retry a failed call with the wrong arguments. Final-answer accuracy alone cannot distinguish these cases. This scorer checks the call sequence, expected error type, and recovery attempt against a task-specific target.

## Install (local development)

```bash
uv pip install -e .
```

The package declares Inspect AI's component entry point for discovery. Import the scorer from Python:

```python
from inspect_tool_trace import tool_trace
```

## Target format

Set the sample's target to a JSON string with one `rounds` array. Each round lists the calls made in one assistant message. For example, the task expects the agent to try a missing item, observe the reported error, and then retry with a corrected identifier.

```python
import json
from inspect_ai import Task
from inspect_ai.dataset import Sample
from inspect_tool_trace import tool_trace

target = {
    "rounds": [
        [
            {
                "function": "lookup",
                "arguments": {"id": "missing"},
                "outcome": "file_not_found",
            }
        ],
        [
            {
                "function": "lookup",
                "arguments": {"id": "present"},
                "outcome": "success",
            }
        ],
    ]
}

# Provide the solver and tools appropriate to your task.
sample = Sample(input="Find the item.", target=json.dumps(target))
task = Task(dataset=[sample], scorer=tool_trace())
```

- The order of rounds matters.
- Calls within the same round are matched as a **multiset**, not a set; repeated calls count separately and parallel call ordering does not affect the score.
- Argument object key order does not matter. JSON types and list order do matter. Numeric representations such as `1` and `1.0` are compared strictly.
- Results are joined by tool-call ID. Outcomes must match `success` or an Inspect `ToolCallError.type`.
- A complete trace with a mismatched call or outcome receives `I`. An incomplete or structurally invalid trace receives an unscored value and reason. Invalid target JSON raises an error.
- Score metadata records round and call counts, the observed error count, and the first mismatched round. Review unscored counts alongside accuracy; unscored samples are excluded from aggregate accuracy.

An empty `rounds` array is an explicit target for no tool calls.

## Validation

```bash
uv run python -m unittest discover -s tests -v
```

The integration test runs Inspect's actual tool executor with deterministic mock model outputs, then rescores a saved evaluation log. Unit tests also cover changed retry arguments, parallel calls, duplicate calls, parsing errors, and invalid traces.

## Scope and limitations

This is a reference-trajectory scorer, not a general semantic task-success judge. Use it only where one expected trajectory is appropriate and the solver preserves all requested tool calls and results in the message history. It scores the requested arguments, not arguments later modified by approvers, sentinels, or tools. Tool success means no Inspect tool error was reported; tool functions returning application errors as ordinary content require separate evaluation.

It requires string or user/system-only inputs, unique call IDs, and complete function-call result messages. It does not support history compaction, deliberately removed tool messages, arbitrary agent bridge histories, custom tools, or provider-side tools whose results are not represented by Inspect tool messages. If complete rounds were removed from the history, the scorer cannot detect that omission; it may grade the remaining history incorrectly. The scorer does not evaluate the final natural-language answer or independently verify external side effects.

The extension is independent of the Inspect AI core project and is not part of the official distribution.
