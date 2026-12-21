"""Check the running loopback API with a single short chat completion."""

import json
import unittest
import urllib.request


def request(path, payload=None):
    body = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        "http://127.0.0.1:8090" + path, data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=30) as response:
        return json.load(response)


class ServerTest(unittest.TestCase):
    def test_mesh_contract(self):
        status = request("/v1/status")
        self.assertEqual(status["service"], "glimmer-rs")
        self.assertTrue(status["loaded"])
        self.assertFalse(status["loading"])
        self.assertGreaterEqual(status["active_requests"], 0)
        self.assertEqual(status["waiting_requests"], status["concurrency"]["queued"])
        props = request("/props")
        self.assertGreater(props["total_slots"], 0)
        self.assertEqual(props["total_slots"], status["concurrency"]["serving"])
        model, = request("/v1/models")["data"]
        self.assertEqual(model["id"], props["model_alias"])
        self.assertEqual(model["owned_by"], status["service"])
        self.assertEqual(model["architecture"]["input_modalities"], ["text"])

        payload = {
            "model": model["id"],
            "messages": [{"role": "user", "content": "Reply only with the word BLUE."}],
            "max_tokens": 128,
            "reasoning_effort": "low",
            "stream": False,
        }
        count = request("/v1/mesh/count_tokens", payload)
        reply = request("/v1/chat/completions", payload)
        self.assertGreater(count["input_tokens"], 0)
        self.assertEqual(reply["usage"]["prompt_tokens"], count["input_tokens"])
        self.assertLessEqual(reply["usage"]["completion_tokens"], payload["max_tokens"])
        choice, = reply["choices"]
        self.assertEqual(choice["finish_reason"], "stop")
        self.assertIn("BLUE", choice["message"]["content"].upper())


if __name__ == "__main__":
    unittest.main()
