"""Live regressions for a quiet loopback server with 16 x 65,536 slots.

The long test writes a synthetic multi-slot prompt, reuses its second
slot and checks the server's actual cache hit length. No tools execute.
"""
import json
import time
import unittest
import urllib.error
import urllib.request
import uuid

from serve_smoke import request


def post(path, payload):
    req = urllib.request.Request("http://127.0.0.1:8090" + path,
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=90)


def complete(prompt, limit=1, **opts):
    with post("/v1/completions", dict(prompt=prompt, max_tokens=limit, temperature=0, **opts)) as r:
        return json.load(r)


def stream(payload, path="/v1/messages"):
    with post(path, dict(payload, stream=True)) as r:
        if r.headers.get_content_type() != "text/event-stream":
            raise AssertionError(f"Expected SSE, received {r.headers.get_content_type()}")
        event = None
        for raw in r:
            line = raw.decode().strip()
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                data = line[5:].strip()
                if data == "[DONE]":
                    return
                value = json.loads(data)
                if path == "/v1/messages" and event != value["type"]:
                    raise AssertionError((event, value["type"]))
                event = None
                yield value


MONTHS = "Continue the sequence. January, February, March, April,"
TEXT = "Alphabet exercise H7. September, October, November,"
MESSAGES = dict(model="glimmer-15-30b", temperature=0, max_tokens=256,
                messages=[dict(role="user", content="Use find_release for client 913, replying only with the returned code.")],
                tools=[dict(name="find_release", description="Look up a release code by client number.",
                            input_schema=dict(type="object", properties={"client_id": {"type": "integer"}},
                                              required=["client_id"]))])


class IdleServer(unittest.TestCase):
    def setUp(self):
        for _ in range(30):
            status = request("/v1/status")
            if status["loaded"] and not status["active_requests"] and not status["waiting_requests"]:
                return
            time.sleep(.1)
        self.fail("Run on an idle Glimmer server")


class LiveRegressions(IdleServer):
    def append(self, prompt, first):
        token = first["choices"][0]["text"]
        self.assertTrue(token)
        extended = prompt + token + ", June, July,"
        ids = request("/tokenize", {"content": prompt})["tokens"]
        continued = request("/tokenize", {"content": extended})["tokens"]
        self.assertEqual(continued[:len(ids)], ids)
        self.assertEqual(len(request("/tokenize", {"content": prompt + token})["tokens"]), len(ids)+1)
        return complete(extended)["timings"]["cache_n"]

    def test_unprocessed_anchor(self):
        prompt = uuid.uuid4().hex + " " + MONTHS
        first = complete(prompt)
        self.assertEqual(self.append(prompt, first), first["usage"]["prompt_tokens"])

    def test_overwritten_continuation_slot(self):
        # A two-slot request initially owns slots 0 and 1. The next request
        # has no prefix in common with A and takes the newly empty slot 1.
        prompt = "Archive " + uuid.uuid4().hex + " data" * 66000 + "\n" + MONTHS
        first = complete(prompt)
        self.assertGreater(first["usage"]["prompt_tokens"], 65536)
        self.assertLess(first["usage"]["prompt_tokens"], 2 * 65536 - 128)
        other = complete("Ω" + uuid.uuid4().hex + " station" * 512)
        self.assertEqual(other["timings"]["cache_n"], 0)
        self.assertLessEqual(self.append(prompt, first), 65536)

    def test_stop_strings(self):
        payload = dict(prompt=TEXT, temperature=0, max_tokens=8)
        parts = [v["choices"][0]["text"] for v in stream(payload, "/v1/completions")]
        self.assertGreater(len(parts[0]), 2)
        self.assertTrue(parts[1])
        for stop, expected in [(parts[0]+parts[1], ""), (parts[0][1:-1], parts[0][:1])]:
            for sse in (False, True):
                with self.subTest(stop=stop, stream=sse):
                    if sse:
                        chunks = [x["choices"][0] for x in stream(dict(payload, stop=stop), "/v1/completions")]
                        text, reason = "".join(c["text"] for c in chunks), chunks[-1]["finish_reason"]
                    else:
                        choice = complete(TEXT, 8, stop=stop)["choices"][0]
                        text, reason = choice["text"], choice["finish_reason"]
                    self.assertEqual((text, reason), (expected, "stop"))

    def test_disabled_tools(self):
        opts = dict(MESSAGES, tool_choice={"type": "none"})
        no_tools = {k: v for k, v in MESSAGES.items() if k != "tools"}
        count = lambda o: request("/v1/messages/count_tokens", o)["input_tokens"]
        answer = request("/v1/messages", opts)
        self.assertNotIn("tool_use", [block["type"] for block in answer["content"]])
        self.assertNotEqual(answer["stop_reason"], "tool_use")
        self.assertEqual(count(opts), count(no_tools))

    def test_required_single_tool(self):
        opts = dict(MESSAGES, tool_choice={"type": "any", "disable_parallel_tool_use": True})
        answer = request("/v1/messages", opts)
        self.assertEqual(answer["stop_reason"], "tool_use")
        (tool,) = [block for block in answer["content"] if block["type"] == "tool_use"]
        self.assertEqual((tool["name"], tool["input"]), ("find_release", {"client_id": 913}))

    def test_unknown_named_tool(self):
        with self.assertRaises(urllib.error.HTTPError) as err:
            request("/v1/messages", dict(MESSAGES, tool_choice={"type": "tool", "name": "missing"}))
        with err.exception:
            self.assertEqual(err.exception.code, 400)

    def test_stop_sequence_in_messages_and_chat(self):
        opts = dict(model="glimmer-15-30b", max_tokens=256, temperature=0,
                    messages=[dict(role="user", content="Return only the string JAY-23-READY")])
        plain = request("/v1/messages", opts)
        text = "".join(b["text"] for b in plain["content"] if b["type"] == "text")
        self.assertIn("-23-", text)
        prefix = text.split("-23-", 1)[0]
        stopped = dict(opts, stop_sequences=["-23-"])
        message = request("/v1/messages", stopped)
        self.assertEqual(message["stop_reason"], "stop_sequence")
        self.assertEqual(message["stop_sequence"], "-23-")
        self.assertEqual("".join(b.get("text", "") for b in message["content"]), prefix)
        events = list(stream(stopped))
        self.assertEqual(events[-2]["delta"], {"stop_reason": "stop_sequence", "stop_sequence": "-23-"})
        self.assertEqual("".join(e.get("delta", {}).get("text", "") for e in events), prefix)
        chat = request("/v1/chat/completions", dict(opts, stop=["-23-"]))
        self.assertEqual(chat["choices"][0]["message"]["content"], prefix)
        self.assertEqual(chat["choices"][0]["finish_reason"], "stop")

    def test_truncated_stream_does_not_publish_tool_input(self):
        events = list(stream(dict(MESSAGES, max_tokens=1,
                                  tool_choice={"type": "tool", "name": "find_release"})))
        self.assertEqual(events[-2]["delta"]["stop_reason"], "max_tokens")
        for event in events:
            self.assertNotEqual(event.get("content_block", {}).get("type"), "tool_use")
            self.assertNotEqual(event.get("delta", {}).get("type"), "input_json_delta")

    def test_messages_sse(self):
        events = list(stream(dict(MESSAGES, tool_choice={"type": "tool", "name": "find_release"})))
        self.assertEqual(events[0]["type"], "message_start")
        self.assertEqual(events[-1]["type"], "message_stop")
        self.assertEqual(events[-2]["type"], "message_delta")
        self.assertEqual(events[-2]["delta"]["stop_reason"], "tool_use")
        self.assertGreater(events[-2]["usage"]["output_tokens"], 0)
        blocks = []
        active = None
        for event in events[1:-2]:
            if event["type"] == "content_block_start":
                self.assertIsNone(active)
                active = event["index"]
                self.assertEqual(active, len(blocks))
                blocks.append((event["content_block"], []))
            elif event["type"] == "content_block_delta":
                self.assertEqual(event["index"], active)
                blocks[active][1].append(event["delta"])
            else:
                self.assertEqual(event["type"], "content_block_stop")
                self.assertEqual(event["index"], active)
                active = None
        self.assertIsNone(active)
        (tool, deltas), = [(b, ds) for b, ds in blocks if b["type"] == "tool_use"]
        self.assertTrue(tool["id"])
        self.assertEqual(tool["name"], "find_release")
        self.assertTrue(all(d["type"] == "input_json_delta" for d in deltas))
        self.assertEqual(json.loads("".join(d["partial_json"] for d in deltas)), {"client_id": 913})


if __name__ == "__main__":
    unittest.main()
