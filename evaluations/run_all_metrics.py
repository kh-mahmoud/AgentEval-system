import sys
from pathlib import Path
from uuid import uuid7

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "agent")
)

from agent import agent
from dataset import dataset
from metrics import metrics

from deepeval.integrations.langchain import CallbackHandler
from deepeval.test_case import LLMTestCase, ToolCall
from deepeval.tracing.tracing import trace_manager


def tools_from_response(response):
    tools = []
    for message in response["messages"]:
        for call in getattr(message, "tool_calls", []) or []:
            tools.append(ToolCall(name=call["name"], input_parameters=call["args"]))
    return tools


results = {type(metric).__name__: [] for metric in metrics}

for golden in dataset.goldens:
    response = agent.invoke(
        {"messages": [{"role": "user", "content": golden.input}]},
        config={
            "configurable": {"thread_id": str(uuid7())},
            "callbacks": [CallbackHandler()],
        },
    )

    test_case = LLMTestCase(
        input=golden.input,
        actual_output=response["structured_response"].answer,
        expected_output=golden.expected_output,
        tools_called=tools_from_response(response),
        expected_tools=golden.expected_tools,
    )

    traces = trace_manager.get_all_traces()
    if traces and traces[-1].root_spans:
        test_case._trace_dict = trace_manager.create_nested_spans_dict(
            traces[-1].root_spans[0]
        )

    for metric in metrics:
        name = type(metric).__name__
        try:
            metric.measure(test_case)
            results[name].append((metric.score, metric.success))
        except Exception as e:
            results[name].append((None, False))
            print(f"{golden.additional_metadata['id']} {name} ERROR: {e}")

print("\n=== Combined metric results ===")
print(f"{'Metric':<24} {'Score':>8} {'Passed':>8} {'Failed':>8} {'Errors':>8}")
for name, entries in results.items():
    scores = [score for score, _ in entries if score is not None]
    avg = sum(scores) / len(scores) if scores else 0.0
    passed = sum(1 for score, success in entries if score is not None and success)
    failed = sum(1 for score, success in entries if score is not None and not success)
    errors = sum(1 for score, _ in entries if score is None)
    print(f"{name:<24} {avg:>7.1%} {passed:>8} {failed:>8} {errors:>8}")
