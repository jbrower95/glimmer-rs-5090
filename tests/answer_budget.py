"""Live tests for an idle loopback server started with --reserve-answer."""

import unittest

from serve_smoke import request


class BudgetTest(unittest.TestCase):
    def complete(self, prefix="", **options):
        body = {
            "model": "glimmer-15-30b",
            "messages": [{"role": "user", "content": prefix + "Write a 300-word story about a lighthouse keeper."}],
            "max_tokens": 128,
            "temperature": 0,
            "stream": False,
            **options,
        }
        reply = request("/v1/chat/completions", body)
        choice, = reply["choices"]
        self.assertTrue(choice["message"]["content"].strip())
        self.assertLessEqual(reply["usage"]["completion_tokens"], body["max_tokens"])
        budget = reply["timings"]["budget"]
        self.assertIsNotNone(budget)
        self.assertGreaterEqual(budget["tokens_before"], body["max_tokens"] // 2)
        self.assertLess(budget["tokens_before"] + budget["header_tokens"], body["max_tokens"])
        self.assertGreater(budget["transition_ms"], 0)
        return budget

    def test_short_context(self):
        self.assertGreater(self.complete()["tree_windows"], 0)
        self.assertEqual(self.complete(answer_tree=False)["tree_windows"], 0)

    def test_long_context(self):
        prefix = "Background details follow. " + "The waves were calm. " * 500 + "\n"
        self.assertEqual(self.complete(prefix)["tree_windows"], 0)


if __name__ == "__main__":
    unittest.main()
