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

    def test_generated_prefix_crossing_attention_window(self):
        # A full sixteen-row verification commits every proposal, leaving
        # enough history for an exact append even after the draft ring wraps.
        for i, length in enumerate((1980, 2047, 2060, 4096, 6100, 8129)):
            with self.subTest(length=length):
                prefix = f"# follow-up guard test {i} P"
                n = len(request("/tokenize", {"content": prefix})["tokens"])
                prompt = prefix + " data" * (length - n)
                first = complete(prompt, 17, seed=15)
                self.assertEqual(first["usage"]["prompt_tokens"], length)
                self.assertEqual(first["timings"]["draft_n_accepted"], 15)
                continuation = first["choices"][0]["text"]
                self.assertEqual(continuation, " data" * 17)
                extended = (prompt + continuation +
                            "\n# Write a Python CLI for tokenizing a file.\nfrom pathlib import Path\n")
                body = dict(prompt=extended, max_tokens=128, seed=6734+i)
                appended = request("/v1/completions", body)
                complete(prefix + " elsewhere", 1)
                rebuilt = request("/v1/completions", body)
                self.assertLess(rebuilt["timings"]["cache_n"], length)
                self.assertEqual(appended["choices"], rebuilt["choices"])
                self.assertEqual(appended["usage"], rebuilt["usage"])
                self.assertEqual(appended["timings"]["cache_n"], length)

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
