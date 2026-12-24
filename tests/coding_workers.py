"""Bounded Python repairs. Run offline checks first. --live uses only the local server.

The model has two tools on one scratch file. Generated code runs only inside
a new networkless bubblewrap sandbox with resource limits. No shell fallback.
"""

import argparse
import itertools
import json
import os
import random
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from serve_smoke import request
from tool_loops import parse, tool

TOOLS = [tool("read", "path"), tool("write", "path", "content")]
TASKS = [
    (
        "runs",
        "Return [value, count] pairs for consecutive runs. Preserve order.",
        "return [[n, x.count(n)] for n in sorted(set(x))]",
    ),
    (
        "intervals",
        "Return the sorted union of the closed integer intervals x as lists. Merge overlaps and shared endpoints, but do not merge merely adjacent intervals.",
        "return sorted(x)",
    ),
    (
        "second",
        "Return the second highest distinct integer, or None when it does not exist.",
        "return sorted(x)[-2]",
    ),
    (
        "balanced",
        "Return whether (), [] and {} nest and match correctly. Ignore other characters.",
        "return x.count('(')==x.count(')')",
    ),
    (
        "dedup",
        "Keep only the last occurrence of each integer. Preserve the order of those last occurrences.",
        "return list(dict.fromkeys(x))",
    ),
    (
        "islands",
        "Return the number of 4-connected components of ones in a rectangular binary grid. Empty grids are valid.",
        "return sum(map(sum, x))",
    ),
    (
        "paths",
        "Normalize an absolute POSIX path to one leading slash. Resolve . and .., clamp at root, collapse slashes and strip trailing slashes except root. No filesystem calls.",
        "return x.rstrip('/')",
    ),
    (
        "spans",
        "Return the length of the longest contiguous subarray of integers summing to zero, or 0 when absent.",
        "return len(x) if sum(x)==0 else 0",
    ),
]


def fixture(index):
    name, spec, broken = TASKS[index % len(TASKS)]
    rng = random.Random(501 + index)
    cases = []
    for n in [0, 1, 3, 7, 12, 20, 40, 60]:
        a = [rng.randint(-3, 3) for _ in range(n)]
        if name == "runs":
            y = [[k, len(list(group))] for k, group in itertools.groupby(a)]
        elif name == "intervals":
            a = [sorted(rng.sample(range(-30, 30), 2)) for _ in range(n)]
            y = []
            for lo, hi in sorted(a):
                if y and lo <= y[-1][1]:
                    y[-1][1] = max(hi, y[-1][1])
                else:
                    y.append([lo, hi])
        elif name == "second":
            y = sorted(set(a))[-2] if len(set(a)) >= 2 else None
        elif name == "balanced":
            a = ["", "x", "[(])", ")}", "a[()]b{}", "[(x)]", "()[", "{[(])}"][
                len(cases)
            ]
            y = a in ("", "x", "a[()]b{}", "[(x)]")
        elif name == "dedup":
            y = [v for j, v in enumerate(a) if v not in a[j + 1 :]]
        elif name == "islands":
            a = [[rng.randrange(2) for _ in range(7)] for _ in range(n)]
            pending = {
                (i, j) for i, row in enumerate(a) for j, v in enumerate(row) if v
            }
            y = 0
            while pending:
                y += 1
                stack = [pending.pop()]
                while stack:
                    i, j = stack.pop()
                    for p in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                        if p in pending:
                            pending.remove(p)
                            stack.append(p)
        elif name == "paths":
            a = "/" + "/".join(
                rng.choice([".", "..", "a", "..", "bin", "", "x.y"]) for _ in a
            )
            y = os.path.normpath("/" + a.lstrip("/"))
        else:
            y = max(
                [0]
                + [
                    j - i
                    for i in range(n)
                    for j in range(i + 1, n + 1)
                    if sum(a[i:j]) == 0
                ]
            )
        cases.append((a, y))
    return name, spec, "def solve(x):\n    " + broken + "\n", cases


def grade(path, cases):
    # The grader compares return values outside the sandbox. Only inputs
    # cross the boundary. Bind one source file and the read-only runtime.
    program = """import json,runpy,sys
solve=runpy.run_path('/solution.py')['solve']
print(json.dumps([solve(v) for v in json.load(sys.stdin)],allow_nan=False))"""
    cmd = [
        "bwrap",
        "--unshare-user",
        "--unshare-all",
        "--disable-userns",
        "--die-with-parent",
        "--new-session",
        "--clearenv",
        "--ro-bind",
        "/usr",
        "/usr",
        "--symlink",
        "usr/lib",
        "lib",
        "--symlink",
        "usr/lib64",
        "lib64",
        "--dev",
        "/dev",
        "--ro-bind",
        str(path),
        "/solution.py",
        "--",
        "/usr/bin/prlimit",
        "--cpu=2",
        "--nproc=1",
        "--as=134217728",
        "--fsize=65536",
        "--",
        "/usr/bin/python3",
        "-ISB",
        "-c",
        program,
    ]
    try:
        with tempfile.TemporaryFile() as out:
            rc = subprocess.run(
                cmd,
                check=False,
                input=json.dumps([a for a, _ in cases]).encode(),
                stdout=out,
                stderr=subprocess.DEVNULL,
                timeout=4,
            ).returncode
            out.seek(0)
            actual = json.loads(out.read(65536)) if rc == 0 else None
        if not isinstance(actual, list) or len(actual) != len(cases):
            return "Execution failed. Keep the solve(x) signature and return JSON-compatible values."
        for (a, y), value in zip(cases, actual):
            if json.dumps(y) != json.dumps(value):
                return f"Failed on solve({a!r}), expected {y!r}."[:350]
        return None
    except (subprocess.TimeoutExpired, ValueError, RecursionError):
        return "Execution or serialization failed."


def check():
    with tempfile.TemporaryDirectory() as root:
        p = Path(root) / "solution.py"
        p.write_text("def solve(x): return x+1\n")
        assert grade(p, [(1, 2)]) is None, "Sandbox unavailable"
        assert grade(p, [(1, 3)]) is not None
        for i in range(16):
            _, _, initial, cases = fixture(i)
            p.write_text(initial)
            assert grade(p, cases) is not None, i

    # A capped turn must be discarded even if its write looks complete.
    seen = []

    def capped(messages, seed):
        seen.append(seed)
        assert not any(m["role"] == "assistant" for m in messages)
        source = "def solve(x): return sorted(set(x))[-2] if len(set(x))>=2 else None"
        call = {
            "id": str(seed),
            "type": "function",
            "function": {
                "name": "write",
                "arguments": json.dumps({"path": "solution.py", "content": source}),
            },
        }
        return {
            "message": {"role": "assistant", "tool_calls": [call]},
            "finish_reason": "length" if len(seen) == 1 else "tool_calls",
        }, 7

    first = worker(2, capped)
    assert first["writes"] == 0 and first["reason"] == "length"
    seen.clear()
    retried = worker(2, capped, retry_length=True)
    assert (
        retried["writes"] == 1 and retried["passed"] and retried["length_retries"] == 1
    )
    assert retried["tokens"] == 14 and len(set(seen)) == 2

    def always_capped(messages, seed):
        choice, cost = capped(messages, seed)
        return dict(choice, finish_reason="length"), cost

    exhausted = worker(2, always_capped, retry_length=True)
    assert (
        exhausted["requests"] == 2
        and exhausted["reason"] == "length"
        and not exhausted["writes"]
    )


def worker(index, complete, retry_length=False):
    name, spec, initial, cases = fixture(index)
    start = time.monotonic()
    prompt = (
        f"Ticket {index}. Fix solve(x) in solution.py. {spec} Python standard library only. "
        "Use read once, then write the complete corrected file. Tests run after a write. "
        "Do not provide prose. Do not print or read stdin. No other files."
    )
    msgs = [{"role": "user", "content": prompt}]
    row = {
        "name": name,
        "ticket": index,
        "passed": False,
        "reason": "limit",
        "requests": 0,
        "tokens": 0,
        "cutoffs": 0,
        "length_retries": 0,
        "writes": 0,
        "repeats": 0,
        "reads": 0,
        "tools": 0,
    }
    with tempfile.TemporaryDirectory() as root:
        path = Path(root) / "solution.py"
        path.write_text(initial)
        for turn in range(5):
            row["requests"] += 1
            choice, tokens = complete(msgs, 16300 + index * 10 + turn)
            row["tokens"] += tokens
            if choice["finish_reason"] == "length":
                row["cutoffs"] += 1
                if retry_length and not row["length_retries"] and turn < 4:
                    row["length_retries"] += 1
                    # Never replay, parse or execute a partial message.
                    reminder = "Your previous output hit the limit. Be concise and call the next tool directly."
                    if row["reads"]:
                        reminder += " Write the corrected file now."
                    msgs.append({"role": "user", "content": reminder})
                    continue
                row["reason"] = "length"
                break
            msg = choice["message"]
            calls = msg.get("tool_calls") or []
            if choice["finish_reason"] != "tool_calls" or len(calls) != 1:
                row["reason"] = choice["finish_reason"]
                break
            try:
                action, argtext = parse(calls[0])
                args = json.loads(argtext)
                if not isinstance(args, dict) or args.get("path") != "solution.py":
                    raise ValueError()
                if action == "read":
                    row["reads"] += 1
                    if row["reads"] > 2:
                        row["reason"] = "repeat_limit"
                        break
                    result = path.read_text()
                    if row["reads"] > 1:
                        row["repeats"] += 1
                        result += "\nThis file was already read successfully. Use write to make the requested change."
                elif (
                    action == "write"
                    and isinstance(args.get("content"), str)
                    and len(args["content"]) <= 8192
                ):
                    row["writes"] += 1
                    path.write_text(args["content"])
                    error = grade(path, cases)
                    if error is None:
                        row.update(passed=True, reason="tested")
                    result = error or "All tests passed"
                else:
                    raise ValueError()
                row["tools"] += 1
                msgs.extend(
                    [
                        msg,
                        {
                            "role": "tool",
                            "tool_call_id": calls[0]["id"],
                            "content": result,
                        },
                    ]
                )
                if row["passed"] or row["writes"] >= 2:
                    if not row["passed"]:
                        row["reason"] = "failed_tests"
                    break
            except (KeyError, TypeError, ValueError):
                row["reason"] = "invalid_tool"
                break
    row["seconds"] = round(time.monotonic() - start, 4)
    return row


def run(n, complete, idle, retry_length=False):
    rows = []
    elapsed = 0
    for i in range(0, 16, n):
        idle()
        t = time.monotonic()
        with ThreadPoolExecutor(n) as pool:
            rows.extend(
                pool.map(lambda j: worker(j, complete, retry_length), range(i, i + n))
            )
        elapsed += time.monotonic() - t
    passed = sum(r["passed"] for r in rows)
    return {
        "agents": n,
        "passed": passed,
        "seconds": round(elapsed, 3),
        "passed_per_min": round(60 * passed / elapsed, 2),
        "length_retries": sum(r["length_retries"] for r in rows),
        "retries": sum(max(0, r["writes"] - 1) for r in rows),
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument(
        "--retry-length",
        action="store_true",
        help="Retry one truncated turn per ticket",
    )
    args = parser.parse_args()
    check()
    if args.live:

        def complete(messages, seed):
            body = {
                "model": "glimmer-15-30b",
                "messages": messages,
                "seed": seed,
                "tools": TOOLS,
                "reasoning_effort": "high",
                "max_tokens": 1536,
                "parallel_tool_calls": False,
            }
            reply = request("/v1/chat/completions", body)
            return reply["choices"][0], reply["usage"]["completion_tokens"]

        def idle():
            for _ in range(10):
                status = request("/v1/status")
                if not status["active_requests"] and not status["waiting_requests"]:
                    return
                time.sleep(0.2)
            raise RuntimeError("Run on an idle server")

        for n in [1, 4, 16]:
            print(json.dumps(run(n, complete, idle, args.retry_length)), flush=True)
