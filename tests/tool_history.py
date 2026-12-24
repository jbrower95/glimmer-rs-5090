"""Exercise the live renderer only. No GPU inference or tool execution."""
import itertools
import json
import unittest
from urllib.error import HTTPError

from serve_smoke import request


def history(names, order, named=()):
    calls = [
        {"type": "function", "id": f"id-{i}",
         "function": {"name": name, "arguments": json.dumps({"path": f"{i}.txt"})}}
        for i, name in enumerate(names)
    ]
    return [
        {"role": "user", "content": "Report the results."},
        {"role": "assistant", "content": None, "tool_calls": calls},
        *[{"role": "tool", "tool_call_id": calls[i]["id"], "content": f"RESULT_{i}",
           **({"name": names[i]} if i in named else {})} for i in order],
    ]


def render(messages):
    return request("/apply-template", {"messages": messages})["prompt"]


class HistoryTest(unittest.TestCase):
    def test_order(self):
        for names in [("read", "bash", "grep"), ("read", "read", "read")]:
            indices = range(len(names))
            ref = render(history(names, indices, indices))
            for i, name in enumerate(names):
                self.assertIn(f'<tool_output name="{name}">\nRESULT_{i}\n</tool_output>', ref)
            for order in itertools.permutations(indices):
                for named in [(), (1,), indices]:
                    with self.subTest(names=names, order=order, named=named):
                        self.assertEqual(render(history(names, order, named)), ref)

    def test_turn_isolation(self):
        first = history(["read", "bash"], [1, 0])
        second = history(["grep", "find"], [1, 0])
        expected = history(["read", "bash"], [0, 1]) + history(["grep", "find"], [0, 1])
        self.assertEqual(render(first + second), render(expected))

    def test_long_repeated_read_history_keeps_each_result(self):
        # Stress the renderer without asking the GPU to generate 108 turns.
        messages = []
        expected = []
        for turn in range(108):
            user, assistant, second, first = history(["read", "read"], [1, 0])
            if not messages:
                messages.append(user)
            for index, result in enumerate([first, second]):
                uid = f"call-{turn}-{index}"
                assistant["tool_calls"][index]["id"] = uid
                result["tool_call_id"] = uid
                result["content"] = f"source s{turn}-{index}: value {index}"
                expected.append(result["content"])
            messages.extend([assistant, second, first])

        prompt = render(messages)
        marker = '<tool_output name="read">\n'
        actual = [block.split("\n</tool_output>", 1)[0] for block in prompt.split(marker)[1:]]
        self.assertEqual(actual, expected)
        # A correction to the newest result must survive the repeated prefix.
        messages[-2]["content"] = "updated final result"
        self.assertEqual(render(messages), prompt.replace(expected[-1], "updated final result"))

    def test_loop_advisory_is_bounded_and_switchable(self):
        from tool_loops import TOOLS
        from tool_loops import history as fixture
        def prompt(messages, **opts):
            body = dict(messages=messages, tools=TOOLS, **opts)
            text = request("/apply-template", body)["prompt"]
            counted = request("/v1/mesh/count_tokens", body)["input_tokens"]
            self.assertEqual(len(request("/tokenize", {"content": text})["tokens"]), counted)
            return text

        for case in ["pair108", "grep", "sed", "alternating"]:
            msgs = fixture(case, True)
            self.assertEqual(prompt(msgs).count("[Server advisory:"), 1)
            self.assertNotIn("[Server advisory:", prompt(msgs, loop_guard=False))
            msgs[-1]["content"] = "new results"
            self.assertNotIn("[Server advisory:", prompt(msgs))

    def test_unknown_result(self):
        messages = history(["read", "bash"], [0, 1])
        messages[-1]["tool_call_id"] = "unknown"
        with self.assertRaises(HTTPError) as e:
            render(messages)
        e.exception.close()
        self.assertEqual(e.exception.code, 400)


if __name__ == "__main__":
    unittest.main()
