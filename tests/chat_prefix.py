"""Long, reserialized API histories on an idle local Glimmer. No tools execute."""

import json
import unittest
import uuid

from serve_regressions import IdleServer, request


class ChatPrefix(IdleServer):
    def test_replaced_reply_and_repeated_prompt(self):
        # The next client turn deliberately omits the sampled 32 tokens.
        # Validate the actual rendered token prefix and the GPU prefill delta.
        messages = [
            dict(role="system", content=uuid.uuid4().hex + " sample" * 7400),
            dict(role="user", content="Describe stable sorting in detail."),
        ]
        tools = [dict(type="function", function=dict(
            name="lookup", parameters=dict(type="object", required=["id"],
                properties={"id": dict(type="integer")})))]
        previous = []
        for i in range(5):
            body = dict(model="glimmer-15-30b", messages=messages, tools=tools,
                        reasoning_effort="high", max_completion_tokens=32,
                        seed=135792 + i, cache_prompt=True)
            prompt = request("/apply-template", body)["prompt"]
            ids = request("/tokenize", dict(content=prompt))["tokens"]
            self.assertGreater(len(ids), 4096)
            self.assertEqual(ids[:len(previous)], previous)
            result = request("/v1/chat/completions", body)
            t = result["timings"]
            self.assertEqual(result["usage"]["prompt_tokens"], len(ids))
            self.assertEqual(result["usage"]["completion_tokens"], 32)
            self.assertEqual(t["prompt_n"] + t["cache_n"], len(ids))
            if previous:
                self.assertEqual(t["cache_n"], len(previous))
            previous = ids
            if i == 4:
                # The reply has advanced the draft ring past the start of
                # this prompt's tail. Rebuild all taps and compare outputs.
                repeat = request("/v1/chat/completions", body)
                self.assertEqual(repeat["timings"]["cache_n"], len(ids) - 2048)
                self.assertEqual(result["choices"], repeat["choices"])
            elif i % 2:
                messages.extend([
                    dict(role="assistant", content="Done."),
                    dict(role="user", content=" more" * 170 + f"\nExplain part {i}."),
                ])
            else:
                call = dict(id=f"call_{i}", type="function",
                            function=dict(name="lookup", arguments=json.dumps({"id": i})))
                messages.extend([
                    dict(role="assistant", content=None, tool_calls=[call]),
                    dict(role="tool", tool_call_id=call["id"], content=" result" * 215),
                ])


if __name__ == "__main__":
    unittest.main()
