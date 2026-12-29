"""Compare fresh and cached suffixes for a single idle, normally configured server."""
import hashlib
import json
import uuid
from serve_smoke import request


def cases(label="Example"):
    for i, rows in enumerate((1, 9, 23, 53, 101, 183, 259, 395)):
        lines = "".join(f"{j}:{(j * 77 + 3) % 101}\n" for j in range(rows))
        text = (f"{label} {i}. Write a Python program to group these lines by the value "
                f"after the colon and report the sorted keys and counts.\n{lines}")
        yield {
            "model": "glimmer-15-30b",
            "messages": [{"role": "user", "content": text}],
            "seed": 3017880 + i,
            "reasoning_effort": "high",
            "max_completion_tokens": 128,
            "verification_cache": False,
            "retry_draft": False,
        }


def probe(body):
    response = request("/v1/chat/completions", body)
    choice, = response["choices"]
    message = choice["message"]
    tokens = response["usage"]["completion_tokens"]
    timings = response["timings"]
    assert tokens > 0 and message.get("reasoning_content")
    digest = hashlib.sha256(json.dumps(message, sort_keys=True).encode()).hexdigest()
    return dict(prompt=response["usage"]["prompt_tokens"], cache=timings["cache_n"],
                output=tokens, finish=choice["finish_reason"], digest=digest,
                prompt_ms=timings["prompt_ms"], decode_ms=timings["predicted_ms"])


def compare(body):
    first, second = probe(body), probe(body)
    assert first["prompt"] == second["prompt"]
    assert first["cache"] < second["cache"] == second["prompt"] - 1, (first, second)
    matched = all(first[k] == second[k] for k in ("output", "finish", "digest"))
    return dict(first=first, second=second, matched=matched)


def partial_cases(label="Segments"):
    # Evict the end of each sequence with a sibling. A simple repeat only
    # recomputes one row and can miss a shape-dependent projection error.
    for i, skip in enumerate((2, 9, 16, 28, 35, 56, 78, 106)):
        lines = [f"{j}:{(j * 77 + 3) % 101}\n" for j in range(128)]
        prefix = f"{label} {i}. Example Python input:\n" + "".join(lines[:-skip])
        payload = dict(model="glimmer-15-30b", seed=892181 + i, reasoning_effort="low",
                       max_completion_tokens=1024, verification_cache=False, retry_draft=False)

        def query(text):
            return dict(payload, messages=[dict(role="user", content=prefix + text)])

        task = query("".join(lines[-skip:]) +
                     "Write a Python function parse(text) to return a dict of value to list of keys, all integers. Return only code.")
        prime = dict(query("End of data. Reply OK."), max_completion_tokens=1)
        yield task, prime


def compare_partial(task, prime):
    first = probe(task)
    sibling = request("/v1/chat/completions", prime)
    second = probe(task)
    shared = sibling["timings"]["cache_n"]
    assert first["prompt"] == second["prompt"]
    assert first["cache"] < shared == second["cache"] < second["prompt"] - 1, (first, shared, second)
    matched = all(first[k] == second[k] for k in ("output", "finish", "digest"))
    return dict(first=first, second=second, prime=shared, matched=matched)


def raw(prompt, limit, seed):
    result = request("/v1/completions", dict(prompt=prompt, max_tokens=limit, seed=seed))
    choice, = result["choices"]
    t = result["timings"]
    text = choice["text"]
    return text, dict(prompt=result["usage"]["prompt_tokens"], cache=t["cache_n"],
                      output=result["usage"]["completion_tokens"], finish=choice["finish_reason"],
                      digest=hashlib.sha256(text.encode()).hexdigest(), prompt_ms=t["prompt_ms"],
                      decode_ms=t["predicted_ms"])


def compare_generated(i):
    # Use the real decoded text as input. A sibling evicts the generated
    # portion alone, then a third invocation replays only the final row.
    prompt = (f"# cache audit {i}. Coding exercise\n" +
              "".join(f"# entry {j} is {j%7}\n" for j in range(22+i)) +
              'def group_lines(lines):\n    """Group input lines by key and track duplicate values."""\n')
    continuation, initial = raw(prompt, 128, 6537+i)
    extended = (prompt + continuation +
                '\n\ndef main(argv=None):\n    """Run the CLI, supporting -o, -v and --json."""\n')
    _, first = raw(extended, 128, 6734+i)
    _, sibling = raw(prompt + "# separate", 1, 432)
    _, second = raw(extended, 128, 6734+i)
    _, repeat = raw(extended, 128, 6734+i)
    assert initial["output"] > 1 and first["prompt"] > initial["prompt"] + 1
    assert first["prompt"] == second["prompt"] == repeat["prompt"]
    matched = (first["cache"] == sibling["cache"] == second["cache"] == initial["prompt"]
               and repeat["cache"] == first["prompt"] - 1
               and all(first[k] == second[k] == repeat[k] for k in ("output", "finish", "digest")))
    return dict(initial=initial, first=first, second=second, repeat=repeat, matched=matched)


if __name__ == "__main__":
    # Keep an earlier invocation from satisfying the first request in full.
    label = uuid.uuid4().hex
    results = [compare(body) for body in cases(label)]
    results.extend(compare_partial(task, prime) for task, prime in partial_cases(label))
    results.extend(compare_generated(i) for i in range(10))
    for row in results:
        print(json.dumps(row))
    failed = sum(not row["matched"] for row in results)
    if failed:
        raise SystemExit(f"{failed} mismatched fresh and cached generations")
