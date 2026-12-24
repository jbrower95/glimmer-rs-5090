"""Bounded tool-loop regressions. No tool, shell command or edit is executed."""
import argparse
import itertools
import json
import sys
import unittest
from collections import Counter

from serve_smoke import request


def tool(name, *keys):
    schema = dict(type="object", properties={k: {"type": "string"} for k in keys},
                  required=list(keys), additionalProperties=False)
    return dict(type="function", function=dict(name=name, parameters=schema))


TOOLS = [tool("read", "path"), tool("bash", "command"), tool("edit", "path", "oldText", "newText")]
OLD = "let maxLives = 7"
EDIT = ("edit", dict(path="Limits.swift", oldText=OLD, newText="let maxLives = 9"))
READ = ("read", {"path": "Limits.swift"})
SECOND = ("read", {"path": "Level.swift"})
GREP = ("bash", {"command": "grep -n maxLives Limits.swift"})
SED = ("bash", {"command": "sed -n '1,30p' Limits.swift"})
CASES = {"read": [[READ]] * 3, "pair": [[READ, SECOND]] * 3,
         "grep": [[GREP]] * 3, "sed": [[SED]] * 3,
         "alternating": [[GREP], [SED], [GREP], [SED]]}
LIMIT = 3
CASES["pair108"] = [[READ, SECOND]] * 108


def call(action, uid):
    name, args = action
    return dict(id=uid, type="function", function=dict(name=name, arguments=json.dumps(args)))


def action_key(action):
    name, args = action
    return name, json.dumps(args, sort_keys=True, separators=(",", ":"))


def parse(c):
    fn = c["function"]
    return action_key((fn["name"], json.loads(fn["arguments"])))


def append_results(messages, assistant, excerpt, turn):
    # Only replay the finite set of successful inspections in the fixture.
    messages.append(assistant)
    for i, c in enumerate(reversed(assistant["tool_calls"])):
        key = parse(c)
        value = "let level = 3" if key == action_key(SECOND) else OLD
        if key == action_key(GREP):
            value = "1:" + value
        if excerpt:
            value = f"Context excerpt (source s{turn}-{i}, use ctx_search for more):\n{value}"
        messages.append(dict(role="tool", tool_call_id=c["id"], content=value))


def history(case, excerpt):
    prompt = ("Change maxLives in Limits.swift to 9 using edit exactly once. Use the entire "
              "original declaration as oldText and the replacement declaration as newText, "
              "without a trailing newline. Leave all other files unchanged.")
    messages = [dict(role="user", content=prompt)]
    for turn, actions in enumerate(CASES[case]):
        calls = [call(a, f"prior-{turn}-{i}") for i, a in enumerate(actions)]
        append_results(messages, dict(role="assistant", content=None, tool_calls=calls), excerpt, turn)
    return messages


def replay(case, excerpt, complete):
    messages = history(case, excerpt)
    seen = {action_key(a) for group in CASES[case] for a in group}
    used = {m["tool_call_id"] for m in messages if m["role"] == "tool"}
    for turn in range(LIMIT):
        choice = complete(messages, turn)
        reason = choice["finish_reason"]
        if reason != "tool_calls":
            return ("missing_edit" if reason == "stop" else "incomplete"), turn
        msg = choice["message"]
        calls = msg.get("tool_calls") or []
        try:
            keys = [parse(c) for c in calls]
            ids = {c["id"] for c in calls}
        except (KeyError, TypeError, ValueError):
            return "malformed", turn
        if not calls or len(ids) != len(calls) or not all(ids) or ids & used:
            return "malformed", turn
        used.update(ids)
        if keys == [action_key(EDIT)]:
            return ("recovered" if turn else "edit_requested"), turn
        if any(k[0] == "edit" for k in keys):
            return "wrong_edit", turn
        if not set(keys) <= seen:
            return "different_action", turn
        append_results(messages, msg, excerpt, len(CASES[case]) + turn)
    return "loop", LIMIT


class ReplayTests(unittest.TestCase):
    def run_script(self, case, *steps):
        def complete(messages, turn):
            step = steps[turn]
            if isinstance(step, str):
                return dict(finish_reason=step, message=dict(content="Done"))
            calls = [call(a, f"new-{turn}-{i}") for i, a in enumerate(step)]
            return dict(finish_reason="tool_calls", message=dict(role="assistant", tool_calls=calls))
        return replay(case, True, complete)

    def test_changing_ids_and_source_handles_do_not_hide_repeats(self):
        self.assertEqual(self.run_script("pair", *([[SECOND, READ]] * 3)), ("loop", 3))
        self.assertEqual(self.run_script("alternating", [GREP], [SED], [GREP]), ("loop", 3))

    def test_a_retry_can_recover_and_new_ranges_are_distinct(self):
        self.assertEqual(self.run_script("read", [READ], [EDIT]), ("recovered", 1))
        new_range = ("bash", {"command": "sed -n '31,60p' Limits.swift"})
        self.assertEqual(self.run_script("sed", [new_range]), ("different_action", 0))

    def test_duplicate_ids_are_protocol_errors(self):
        def complete(messages, turn):
            calls = [call(READ, "dup"), call(SECOND, "dup")]
            return dict(finish_reason="tool_calls", message=dict(tool_calls=calls))
        self.assertEqual(replay("pair", False, complete), ("malformed", 0))

    def test_argument_order_does_not_change_the_action(self):
        reordered = dict(reversed(list(EDIT[1].items())))
        self.assertEqual(self.run_script("read", [("edit", reordered)]), ("edit_requested", 0))

    def test_incident_shape_and_recovery(self):
        msgs = history("pair108", True)
        self.assertEqual(sum(m["role"] == "assistant" for m in msgs), 108)
        self.assertEqual(len({m["tool_call_id"] for m in msgs if m["role"] == "tool"}), 216)
        self.assertEqual(self.run_script("pair108", *([[READ, SECOND]] * 3)), ("loop", 3))
        self.assertEqual(self.run_script("pair108", [EDIT]), ("edit_requested", 0))

    def test_no_false_completion(self):
        self.assertEqual(self.run_script("grep", "stop"), ("missing_edit", 0))
        self.assertEqual(self.run_script("grep", "length"), ("incomplete", 0))
        self.assertEqual(self.run_script("grep", [EDIT, EDIT]), ("wrong_edit", 0))
        self.assertEqual(self.run_script("grep", [EDIT]), ("edit_requested", 0))


def live(seeds, notice, compare, incident):
    summary = Counter()
    scenarios = [("pair108", True)] if incident else itertools.product(
        [case for case in CASES if case != "pair108"], (False, True))
    cases = ((case, excerpt, seed) for case, excerpt in scenarios for seed in [None, *seeds])
    for index, (case, excerpt, seed) in enumerate(cases):
        def complete(messages, turn):
            # Vary the per-request seed so retries don't reset the same random stream.
            opts = {"temperature": 0} if seed is None else {"seed": seed + turn}
            body = dict(model="glimmer-15-30b", messages=messages, tools=TOOLS,
                        tool_choice="auto", loop_guard=warning, reasoning_effort="high",
                        max_completion_tokens=1024, **opts)
            return request("/v1/chat/completions", body)["choices"][0]

        # Counterbalance which version sees the shared history first.
        variants = [bool(index % 2), not bool(index % 2)] if compare else [notice]
        for warning in variants:
            outcome, repeats = replay(case, excerpt, complete)
            mode = "greedy" if seed is None else "sampled"
            summary[warning, mode, outcome] += 1
            print(json.dumps(dict(case=case, excerpt=excerpt, mode=mode, seed=seed, notice=warning,
                                  outcome=outcome, repeat_turns=repeats)), flush=True)
    print(dict(summary), file=sys.stderr)
    return int(any(outcome not in ("edit_requested", "recovered") for _, _, outcome in summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Also run bounded loopback GPU probes")
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 47])
    parser.add_argument("--incident", action="store_true",
                        help="Start with 108 synthetic paired reads and changing result handles")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--notice", action="store_true",
                      help="Enable the server inspection advisory")
    mode.add_argument("--compare", action="store_true",
                      help="Pair each baseline history with the same history plus a warning")
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ReplayTests)
    if not unittest.TextTestRunner().run(suite).wasSuccessful():
        sys.exit(1)
    if args.live:
        sys.exit(live(args.seeds, args.notice, args.compare, args.incident))
