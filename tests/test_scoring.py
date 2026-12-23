import asyncio
import json
import math
import tempfile
import unittest
from types import SimpleNamespace

from inspect_ai import Task, eval, score
from inspect_ai.dataset import Sample
from inspect_ai.log import read_eval_log
from inspect_ai.model import (
    ChatCompletionChoice,
    ChatMessageAssistant,
    ChatMessageTool,
    ChatMessageUser,
    ModelOutput,
    get_model,
)
from inspect_ai.scorer import CORRECT, INCORRECT, Target
from inspect_ai.solver import generate, solver, use_tools
from inspect_ai.tool import ToolCall, ToolCallError, tool

from inspect_tool_trace import tool_trace
from inspect_tool_trace.scoring import grade_trace, parse_expected


def expected(*rounds):
    return json.dumps({"rounds": list(rounds)})


def spec(function="lookup", arguments=None, outcome="success"):
    return {"function": function, "arguments": arguments or {}, "outcome": outcome}


def request(*calls):
    return ChatMessageAssistant(content="", tool_calls=list(calls))


def call(id, arguments=None, **kwargs):
    return ToolCall(id=id, function="lookup", arguments=arguments or {}, **kwargs)


def result(id, outcome=None, function="lookup"):
    return ChatMessageTool(
        content="ok" if outcome is None else "",
        tool_call_id=id,
        function=function,
        error=ToolCallError(type=outcome, message="fixture error") if outcome else None,
    )


class ScoreTests(unittest.TestCase):
    def test_unexecuted_malformed_call_records_cancellation(self):
        messages = [
            request(call("a", parse_error="invalid JSON")),
            result("a", "cancelled"),
        ]
        self.assertEqual(
            grade_trace(messages, expected([spec(outcome="cancelled")])).value,
            CORRECT,
        )

    def test_python_only_argument_values_are_not_coerced(self):
        for arguments, target in [
            ({"x": {1: "value"}}, {"x": {"1": "value"}}),
            ({"x": (1, 2)}, {"x": [1, 2]}),
        ]:
            with self.subTest(arguments=arguments):
                grade = grade_trace(
                    [request(call("a", arguments)), result("a")],
                    expected([spec(arguments=target)]),
                )
                self.assertTrue(math.isnan(grade.value))
                self.assertEqual(grade.reason, "invalid_tool_trace")

    def test_demonstration_history_is_unscored_and_target_is_still_validated(self):
        state = SimpleNamespace(
            input=[ChatMessageAssistant(content="example")], messages=[]
        )
        grade = asyncio.run(tool_trace()(state, Target(expected())))
        self.assertTrue(math.isnan(grade.value))
        self.assertEqual(grade.reason, "unsupported_input_history")
        with self.assertRaises(ValueError):
            asyncio.run(tool_trace()(state, Target("not JSON")))

    def test_recovery_matches_error_then_corrected_call(self):
        messages = [
            request(call("a", {"id": "missing"})),
            result("a", "file_not_found"),
            request(call("b", {"id": "present"})),
            result("b"),
        ]
        target = expected(
            [spec(arguments={"id": "missing"}, outcome="file_not_found")],
            [spec(arguments={"id": "present"})],
        )
        grade = grade_trace(messages, target)
        self.assertEqual(grade.value, CORRECT)
        self.assertEqual(grade.metadata["observed_errors"], 1)

    def test_retry_with_wrong_arguments_is_incorrect(self):
        messages = [
            request(call("a", {"id": "missing"})),
            result("a", "file_not_found"),
            request(call("b", {"id": "wrong"})),
            result("b"),
        ]
        grade = grade_trace(
            messages,
            expected(
                [spec(arguments={"id": "missing"}, outcome="file_not_found")],
                [spec(arguments={"id": "present"})],
            ),
        )
        self.assertEqual(grade.value, INCORRECT)
        self.assertEqual(grade.metadata["first_mismatch_round"], 2)

    def test_parallel_calls_are_order_independent(self):
        messages = [
            request(call("b", {"id": 2}), call("a", {"id": 1})),
            result("a"),
            result("b", "timeout"),
        ]
        grade = grade_trace(
            messages,
            expected(
                [
                    spec(arguments={"id": 1}),
                    spec(arguments={"id": 2}, outcome="timeout"),
                ]
            ),
        )
        self.assertEqual(grade.value, CORRECT)

    def test_duplicate_calls_are_counted_not_deduplicated(self):
        messages = [request(call("a"), call("b")), result("a"), result("b")]
        self.assertEqual(grade_trace(messages, expected([spec()])).value, INCORRECT)
        self.assertEqual(
            grade_trace(messages, expected([spec(), spec()])).value, CORRECT
        )

    def test_sequential_rounds_cannot_be_reordered(self):
        messages = [
            request(call("a", {"id": 2})),
            result("a"),
            request(call("b", {"id": 1})),
            result("b"),
        ]
        self.assertEqual(
            grade_trace(
                messages,
                expected([spec(arguments={"id": 1})], [spec(arguments={"id": 2})]),
            ).value,
            INCORRECT,
        )

    def test_nested_json_key_order_does_not_matter(self):
        messages = [request(call("a", {"filter": [{"b": 2, "a": 1}]})), result("a")]
        self.assertEqual(
            grade_trace(
                messages, expected([spec(arguments={"filter": [{"a": 1, "b": 2}]})])
            ).value,
            CORRECT,
        )

    def test_bool_number_string_are_distinct(self):
        messages = [request(call("a", {"id": True})), result("a")]
        for different in (1, "true"):
            self.assertEqual(
                grade_trace(
                    messages, expected([spec(arguments={"id": different})])
                ).value,
                INCORRECT,
            )

    def test_error_is_not_success(self):
        messages = [request(call("a")), result("a", "permission")]
        self.assertEqual(grade_trace(messages, expected([spec()])).value, INCORRECT)

    def test_parse_error_can_be_recorded_but_not_accepted_as_success(self):
        messages = [
            request(call("a", parse_error="invalid JSON")),
            result("a", "parsing"),
        ]
        self.assertEqual(
            grade_trace(messages, expected([spec(outcome="parsing")])).value, CORRECT
        )
        self.assertEqual(grade_trace(messages, expected([spec()])).value, INCORRECT)

    def test_incomplete_or_malformed_trace_is_unscored(self):
        traces = [
            [request(call("a"))],
            [result("a")],
            [request(call("a")), result("a"), result("a")],
            [request(call("a"), call("a"))],
            [request(call("a")), ChatMessageUser(content="next")],
            [request(call("a")), result("a", function="different")],
            [request(call("a", parse_error="bad")), result("a")],
            [request(call("a")), result(None)],
        ]
        for messages in traces:
            with self.subTest(messages=messages):
                grade = grade_trace(messages, expected([spec()]))
                self.assertTrue(math.isnan(grade.value))
                self.assertEqual(grade.reason, "invalid_tool_trace")

    def test_no_call_is_correct_only_when_target_expects_no_calls(self):
        self.assertEqual(grade_trace([], expected()).value, CORRECT)
        self.assertEqual(grade_trace([], expected([spec()])).value, INCORRECT)

    def test_invalid_ground_truth_raises(self):
        for target in (
            "[]",
            '{"rounds":[[]]}',
            '{"rounds":[],"rounds":[]}',
            '{"rounds":[[{"function":"x","arguments":{"x":NaN},"outcome":"success"}]]}',
            '{"rounds":[[{"function":"x","arguments":{},"outcome":"typo"}]]}',
        ):
            with self.subTest(target=target), self.assertRaises(ValueError):
                parse_expected(target)


@tool
def lookup():
    async def execute(id: str) -> str:
        """Look up an item in the test catalogue.

        Args:
            id: Item identifier.
        """
        if id != "present":
            raise FileNotFoundError(id)
        return "found"

    return execute


def model_call(identifier, value):
    return ModelOutput(
        model="mockllm/model",
        choices=[
            ChatCompletionChoice(
                message=request(call(identifier, {"id": value})),
                stop_reason="tool_calls",
            )
        ],
    )


@solver
def scripted_trace():
    async def solve(state, generate):
        value = "wrong" if state.sample_id == "incorrect" else "present"
        state.messages.append(request(call("a", {"id": value})))
        if state.sample_id != "incomplete":
            state.messages.append(result("a"))
        return state

    return solve


class EvalIntegrationTests(unittest.TestCase):
    def test_unscored_samples_are_preserved_and_excluded_from_accuracy(self):
        target = expected([spec(arguments={"id": "present"})])
        with tempfile.TemporaryDirectory() as directory:
            [log] = eval(
                Task(
                    dataset=[
                        Sample(id=i, input="Find the item.", target=target)
                        for i in ("correct", "incorrect", "incomplete")
                    ],
                    solver=scripted_trace(),
                    scorer=tool_trace(),
                ),
                model="mockllm/model",
                display="none",
                log_dir=directory,
                log_realtime=False,
            )
            self.assertEqual(log.status, "success", log.error)
            for checked in (
                log,
                read_eval_log(log.location),
                score(
                    read_eval_log(log.location),
                    scorers=[tool_trace()],
                    action="overwrite",
                    display="none",
                ),
            ):
                scores = {
                    sample.id: next(iter(sample.scores.values()))
                    for sample in checked.samples
                }
                self.assertEqual(scores["correct"].value, CORRECT)
                self.assertEqual(scores["incorrect"].value, INCORRECT)
                self.assertTrue(math.isnan(scores["incomplete"].value))
                self.assertEqual(scores["incomplete"].reason, "invalid_tool_trace")
                self.assertEqual(
                    checked.results.scores[0].metrics["accuracy"].value, 0.5
                )

    def test_real_tool_executor_and_saved_log_rescore(self):
        target = expected(
            [spec(arguments={"id": "missing"}, outcome="file_not_found")],
            [spec(arguments={"id": "present"})],
        )
        model = get_model(
            "mockllm/model",
            custom_outputs=[
                model_call("a", "missing"),
                model_call("b", "present"),
                ModelOutput.from_content("mockllm/model", "done"),
            ],
            memoize=False,
        )
        with tempfile.TemporaryDirectory() as directory:
            logs = eval(
                Task(
                    dataset=[Sample(input="Find the item.", target=target)],
                    solver=[use_tools(lookup()), generate()],
                    scorer=tool_trace(),
                ),
                model=model,
                display="none",
                log_dir=directory,
                log_realtime=False,
            )
            log = logs[0]
            self.assertEqual(log.status, "success", log.error)
            initial = next(iter(log.samples[0].scores.values()))
            self.assertEqual(initial.value, CORRECT)
            self.assertEqual(initial.metadata["observed_errors"], 1)
            restored = score(
                read_eval_log(log.location),
                scorers=[tool_trace()],
                action="overwrite",
                display="none",
            )
            replay = next(iter(restored.samples[0].scores.values()))
            self.assertEqual(replay.value, initial.value)
            self.assertEqual(replay.metadata, initial.metadata)


if __name__ == "__main__":
    unittest.main()
