"""Live tests against an idle loopback server with --reserve-answer."""

import unittest

from serve_smoke import request


class VerificationCacheTest(unittest.TestCase):
    def generate(self, limit=128, cache=True, subject="glacier", **options):
        body = {
            "model": "glimmer-15-30b",
            "messages": [{"role": "user", "content":
                          f"Write a 400-word adventure about a map found on a {subject}."}],
            "max_tokens": limit,
            "temperature": 0,
            "stream": False,
            "verification_cache": cache,
            **options,
        }
        result = request("/v1/chat/completions", body)
        t = result["timings"]
        self.assertLessEqual(t["predicted_n"], limit)
        self.assertTrue(result["choices"][0]["message"]["content"].strip())
        return (result["choices"], result["usage"]), t

    def test_server_override(self):
        status = request("/v1/status")
        if status["verification_cache"]:
            self.skipTest("requires --no-verification-cache")
        self.assertTrue(status["reserve_answer"])
        self.generate(cache=False)
        reference, _ = self.generate(cache=False)
        for _ in range(2):
            reply, timing = self.generate(cache=True)
            self.assertEqual(reply, reference)
            self.assertGreater(timing["decode_windows"], 0)
            self.assertEqual(timing["checkpoint_hits"], 0)
            self.assertEqual(timing["budget"]["retry_windows"], 0)

    def test_repeated_and_diverging_verification(self):
        if not request("/v1/status")["verification_cache"]:
            self.skipTest("requires verification caching")
        # Compare on the same KV prefix. The first prefill can have different
        # numerical rounding than the single-token prefill on a slot hit.
        self.generate(cache=False)
        reference, off = self.generate(cache=False)
        self.assertEqual(off["checkpoint_hits"], 0)
        recorded, _ = self.generate()
        hit, t = self.generate()
        self.assertEqual(recorded, reference)
        self.assertEqual(hit, reference)
        self.assertGreater(t["checkpoint_hits"], 0)
        self.assertEqual(t["checkpoint_hits"], t["decode_windows"])
        self.assertEqual(t["budget"]["retry_windows"], 0)
        self.assertEqual(t["budget"]["tokens_before"], off["budget"]["tokens_before"])

        # The same prompt with a different answer cutoff diverges mid-trace.
        changed_ref, _ = self.generate(192, cache=False)
        changed, t = self.generate(192)
        self.assertEqual(changed, changed_ref)
        self.assertGreater(t["checkpoint_hits"], 0)
        self.assertLess(t["checkpoint_hits"], t["decode_windows"])
        replay, _ = self.generate()
        self.assertEqual(replay, reference)
        _, t = self.generate(answer_tree=False)
        self.assertEqual(t["checkpoint_hits"], 0)
        _, t = self.generate(retry_draft=True)
        self.assertEqual(t["checkpoint_hits"], 0)

    def test_trace_limit(self):
        if not request("/v1/status")["verification_cache"]:
            self.skipTest("requires verification caching")
        self.generate(512, subject="schooner", cache=False)
        reference, _ = self.generate(512, subject="schooner", cache=False)
        self.generate(512, subject="schooner")
        hit, t = self.generate(512, subject="schooner")
        self.assertEqual(hit, reference)
        self.assertEqual(t["checkpoint_hits"], min(64, t["decode_windows"]))


if __name__ == "__main__":
    unittest.main()
