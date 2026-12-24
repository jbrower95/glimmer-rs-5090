"""Live regression for a truncated linear verification at DFlash's wrap point."""

import unittest
import uuid

from serve_regressions import IdleServer, complete, request


class DraftWrap(IdleServer):
    def check_prefix(self, length):
        prefix = uuid.uuid4().hex
        prefix_n = len(request("/tokenize", {"content": prefix})["tokens"])
        prompt = prefix + " data" * (length - prefix_n)
        first = complete(prompt, 2)
        self.assertEqual(first["usage"]["prompt_tokens"], length)
        self.assertEqual(first["usage"]["completion_tokens"], 2)
        self.assertEqual(first["timings"]["decode_windows"], 1)
        # GPU writes the anchor and every accepted proposal to the draft ring.
        end = length + 1 + first["timings"]["draft_n_accepted"]
        other = complete(prefix + " data" * 1000 + " different", 1)
        return end, other["timings"]["cache_n"], prefix_n + 1000

    def test_truncated_window_does_not_reuse_overwritten_taps(self):
        end, hit, expected = self.check_prefix(1980)
        self.assertLessEqual(end, 2048)
        self.assertEqual(hit, expected)
        end, hit, expected = self.check_prefix(2046)
        self.assertGreater(end, 2048, "fixture must wrap the draft ring")
        self.assertLess(
            hit, expected, f"GPU committed through {end} despite output limit"
        )


if __name__ == "__main__":
    unittest.main()
