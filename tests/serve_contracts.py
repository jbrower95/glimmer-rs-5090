"""HTTP contract tests for an idle loopback Glimmer server. No tool is executed."""
import json
import unittest
import urllib.error

from serve_regressions import IdleServer, post, stream
from serve_smoke import request


def base(content):
    return dict(model="glimmer-15-30b", temperature=0, max_tokens=256,
                messages=[dict(role="user", content=content)])


def lookup(name):
    return dict(name=name, description="Look up a client", input_schema=dict(
        type="object", properties=dict(client_id=dict(type="integer")), required=["client_id"]))


class Contracts(IdleServer):
    def assert_invalid(self, path, opts, fragment):
        with self.assertRaises(urllib.error.HTTPError) as exc:
            with post(path, opts):
                pass
        with exc.exception as response:
            self.assertEqual(response.code, 400)
            self.assertIn(fragment, str(json.load(response)["error"]).lower())

    def test_error_flag_survives_conversion(self):
        opts = base("An archive check ran. If the archive tool returned an error reply FAILED, "
                    "otherwise reply OK. An empty return alone is normal.")
        opts.update(tools=[dict(name="archive", description="Check archive.",
                                input_schema=dict(type="object", properties={}))],
                    tool_choice={"type": "none"})
        result = dict(type="tool_result", tool_use_id="toolu_check", content="")
        opts["messages"].extend([
            dict(role="assistant", content=[dict(type="tool_use", id="toolu_check",
                                                 name="archive", input={})]),
            dict(role="user", content=[result])])
        counts = []
        for error, expected in [(False, "OK"), (True, "FAILED")]:
            result["is_error"] = error
            count = request("/v1/messages/count_tokens", opts)["input_tokens"]
            answer = request("/v1/messages", opts)
            self.assertEqual(count, answer["usage"]["input_tokens"])
            counts.append(count)
            self.assertEqual(answer["stop_reason"], "end_turn")
            self.assertEqual("".join(b.get("text", "") for b in answer["content"]).strip(), expected)
        self.assertGreater(counts[1], counts[0])

    def test_invalid_openai_choice(self):
        for choice in ["required", {"type": "function", "function": {"name": "missing"}}]:
            with self.subTest(choice=choice):
                opts = dict(base("Say BLUE."), tool_choice=choice, max_tokens=8)
                self.assert_invalid("/v1/chat/completions", opts, "tool_choice")
                self.assert_invalid("/v1/mesh/count_tokens", opts, "tool_choice")

    def test_openai_named_call_and_cutoff(self):
        opts = base("Call lookup once for client 913.")
        tools = [dict(type="function", function=dict(
            name=n, parameters=lookup(n)["input_schema"])) for n in ("lookup", "other")]
        opts.update(tools=tools, tool_choice=dict(type="function", function=dict(name="lookup")),
                    parallel_tool_calls=False)
        path = "/v1/chat/completions"
        choice = request(path, opts)["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        (call,) = choice["message"]["tool_calls"]
        self.assertEqual(call["function"]["name"], "lookup")
        self.assertEqual(json.loads(call["function"]["arguments"]), {"client_id": 913})
        for budget, reason in [(1, "length"), (256, "tool_calls")]:
            chunks = list(stream(dict(opts, max_completion_tokens=budget), path))
            choices = [c for chunk in chunks for c in chunk["choices"]]
            self.assertEqual(choices[-1]["finish_reason"], reason)
            calls = [tc for c in choices for tc in c["delta"].get("tool_calls", [])]
            if budget == 1:
                self.assertEqual(calls, [])
                self.assertFalse(any("<atem:" in json.dumps(c) for c in choices))
            else:
                (call,) = calls
                self.assertEqual(call["function"]["name"], "lookup")
                self.assertEqual(json.loads(call["function"]["arguments"]), {"client_id": 913})

    def test_stream_error_is_not_bare_done(self):
        for streaming in [True, False]:
            with self.subTest(stream=streaming):
                self.assert_invalid("/v1/completions", dict(prompt="", stream=streaming), "prompt")

    def test_reserved_channels(self):
        for name in ("self", "commentary", "user"):
            with self.subTest(name=name):
                opts = base(f"Call {name} once for client 913.")
                tool = lookup(name)
                opts.update(tools=[tool], tool_choice={"type": "tool", "name": name})
                self.assert_invalid("/v1/messages", opts, "reserved")
                self.assert_invalid("/v1/messages/count_tokens", opts, "reserved")
                opts.update(tools=[dict(type="function", function=dict(
                    name=name, parameters=tool["input_schema"]))], tool_choice="auto")
                self.assert_invalid("/v1/chat/completions", opts, "reserved")

    def test_history_cannot_replay_reserved_recipient(self):
        opts = base("Look up client 913.")
        opts["messages"].extend([
            dict(role="assistant", content=[dict(type="tool_use", id="a",
                                                name="self", input={"client_id": 913})]),
            dict(role="user", content=[dict(type="tool_result", tool_use_id="a", content="OK")])])
        self.assert_invalid("/v1/messages/count_tokens", opts, "reserved")

    def test_disable_thinking(self):
        opts = dict(base("Reply with just BLUE."), thinking={"type": "disabled"})
        answer = request("/v1/messages", opts)
        self.assertEqual([b["type"] for b in answer["content"]], ["text"])
        self.assertEqual(answer["content"][0]["text"].strip(), "BLUE")
        self.assertEqual(answer["usage"]["input_tokens"],
                         request("/v1/messages/count_tokens", opts)["input_tokens"])
        events = list(stream(opts))
        self.assertEqual(events[-2]["delta"]["stop_reason"], "end_turn")
        self.assertFalse(any("thinking" in json.dumps(e) for e in events))
        text = "".join(e.get("delta", {}).get("text", "") for e in events)
        self.assertEqual(text.strip(), "BLUE")

    def test_disable_thinking_keeps_tool_choice(self):
        opts = dict(base("Call lookup once for client 913."), tools=[lookup("lookup")],
                    thinking={"type": "disabled"})
        for choice in [{"type": "auto"}, {"type": "tool", "name": "lookup"}]:
            with self.subTest(choice=choice):
                events = list(stream(dict(opts, tool_choice=choice)))
                self.assertFalse(any("thinking" in json.dumps(e) for e in events))
                self.assertEqual(events[-2]["delta"]["stop_reason"], "tool_use")
                calls = [e["content_block"]["name"] for e in events
                         if e.get("content_block", {}).get("type") == "tool_use"]
                self.assertEqual(calls, ["lookup"])


if __name__ == "__main__":
    unittest.main()
