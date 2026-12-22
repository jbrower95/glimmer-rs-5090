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

    def test_unknown_result(self):
        messages = history(["read", "bash"], [0, 1])
        messages[-1]["tool_call_id"] = "unknown"
        with self.assertRaises(HTTPError) as e:
            render(messages)
        e.exception.close()
        self.assertEqual(e.exception.code, 400)


if __name__ == "__main__":
    unittest.main()
