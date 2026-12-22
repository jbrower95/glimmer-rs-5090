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
        reasons = ("tree_output_limit", "tree_full_block", "tree_outside_shortlist", "tree_pruned")
        self.assertEqual(sum(budget[k] for k in reasons), budget["tree_windows"])
        self.assertLessEqual(budget["tree_output_limit"], 1)
        return budget

    def test_short_context(self):
        self.assertGreater(self.complete()["tree_windows"], 0)
        self.assertEqual(self.complete(answer_tree=False)["tree_windows"], 0)

    def test_retry_requires_two_opt_ins(self):
        self.assertEqual(self.complete()["retry_windows"], 0)
        first = self.complete(retry_draft=True)
        self.assertEqual(first["retry_windows"], 0)
        retry = self.complete(retry_draft=True)
        self.assertGreater(retry["retry_windows"], 0)
        self.assertLessEqual(retry["retry_accepted"], retry["retry_windows"] * 15)
        self.assertEqual(retry["tokens_before"], first["tokens_before"])
        self.assertEqual(self.complete("At sunrise. ", retry_draft=True)["retry_windows"], 0)
        self.assertEqual(self.complete(answer_tree=False, retry_draft=True)["retry_windows"], 0)

    def test_long_context(self):
        prefix = "Background details follow. " + "The waves were calm. " * 500 + "\n"
        # Tree speculation now wraps sliding-window KV cleanly past 2048 tokens!
        self.assertGreater(self.complete(prefix)["tree_windows"], 0)
        self.assertEqual(self.complete(prefix, answer_tree=False)["tree_windows"], 0)


if __name__ == "__main__":
    unittest.main()
