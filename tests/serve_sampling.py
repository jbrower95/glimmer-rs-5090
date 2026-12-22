"""Run against an idle server. Raw completions expose the first target draw."""
from concurrent.futures import ThreadPoolExecutor
import unittest
from urllib.error import HTTPError

from serve_smoke import request


class SamplingTest(unittest.TestCase):
    def complete(self, **overrides):
        q = dict(prompt="Here is an unusual name for a fictional island: ", max_tokens=44)
        q.update(overrides)
        r = request("/v1/completions", q)
        self.assertGreater(r["usage"]["completion_tokens"], 0)
        return r["choices"][0]["text"]

    def test_default_and_overrides(self):
        self.assertEqual(self.complete(seed=11),
                         self.complete(seed=11, temperature=1, top_p=.95, top_k=64))
        self.assertEqual(self.complete(temperature=0, seed=31),
                         self.complete(top_k=1, seed=22))
        self.assertGreater(len({self.complete() for _ in range(4)}), 1)
        self.assertGreater(len({self.complete(seed=s, max_tokens=1, temperature=3, top_p=1)
                                for s in range(10)}), 1)
        with self.assertRaises(HTTPError) as e:
            self.complete(top_p=1.5)
        e.exception.close()
        self.assertEqual(e.exception.code, 400)

    def test_graph_reuse_across_shortlist_widths(self):
        # Keep prompt shape and seed fixed. Switch between the two captured
        # samplers and greedy before replaying each of the sampled graphs.
        opts = dict(seed=1337, max_tokens=48)
        self.complete(**opts)  # warm the shared prompt prefix
        default = self.complete(**opts)
        full = self.complete(**opts, top_k=0, top_p=.92, temperature=1.25)
        self.complete(**opts, top_k=65)
        self.complete(**opts, temperature=0)
        self.assertEqual(default, self.complete(**opts, top_k=64))
        self.assertEqual(full, self.complete(**opts, top_k=-1, top_p=.92, temperature=1.25))

    def test_mixed_batch(self):
        params = [{"temperature": 0}, {"top_k": 1}, {"seed": 47}, {"seed": 84}]
        with ThreadPoolExecutor(4) as pool:
            answers = list(pool.map(lambda opts: self.complete(**opts), params))
        self.assertTrue(all(answers))
        self.assertNotEqual(answers[2], answers[3])


if __name__ == "__main__":
    unittest.main()
