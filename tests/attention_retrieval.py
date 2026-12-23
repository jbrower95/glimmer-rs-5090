"""Score synthetic long-context retrieval on the local Glimmer server."""
import argparse
import hashlib
import itertools
import json
import random
import statistics
import sys
import time
import unittest
from pathlib import Path

from serve_smoke import request

KEYS = ("LIME", "ROSE", "INDIGO")
QUERY = ("ROSE", "LIME", "TEAL", "INDIGO")
QUESTION = ("Return only a JSON array containing the marker values for ROSE, LIME, "
            "TEAL, INDIGO in that order. Use null if a marker is missing.")


def telemetry(size, seed):
    tag = f"probe-{seed}-0-{size}"
    rng = random.Random(tag)
    rows = [hashlib.sha256(tag.encode()).hexdigest()[:10] + " | Telemetry"]
    for _ in range((size - 86) // 27):
        station = rng.choice(["red", "blue", "green", "black"])
        rows.append(f"station={station} site={rng.randrange(1000):03} "
                    f"latency={rng.randrange(100, 900)}ms requests={rng.randrange(100, 900)} "
                    f"errors={rng.randrange(25):02} status={rng.choice(['ok', 'retry'])}")
    return rows


def notes(rng):
    cities = ("Belfast", "Osaka", "Sydney", "Quito", "Faro", "La Paz",
              "Nairobi", "Denver", "Zurich", "Tokyo", "Milan", "Delhi")
    rows = []
    for _ in range(540):
        city, v, day = rng.choice(cities), rng.randrange(100000, 999999), rng.randrange(1, 27)
        rows.append(rng.choice([
            f"{city}, May {day} — logistics confirmed ticket {v}. Next delivery next month.",
            f"Batch {v} arrived at {city} depot. The status was pending as of May {day}.",
            f"Please note memo {v} from {city} about route {day} has been archived.",
            f"event={v} office={city} action=archive priority={day}",
        ]))
    return rows


def case(group, seed, rows, order, rng):
    markers = {}
    for tenth, name in zip((1, 5, 9), order):
        markers[name] = f"REF-{rng.randrange(100000, 999999)}"
        rows[tenth * len(rows) // 10] = f"Marker {name} value {markers[name]}"
    return group, seed, "\n".join(rows + [QUESTION]), [markers.get(k) for k in QUERY]


def cases():
    # Preserve the seeds and inputs used to reproduce sliding-ring overwrite.
    for size, group in [(3150, "2.4k control"), (30000, "22k telemetry"), (85000, "63k telemetry")]:
        for rep in range(2):
            seed = 81233 + size + rep
            yield case(group, seed, telemetry(size, seed), ("LIME", "INDIGO", "ROSE"), random.Random(seed))
    for rep, order in enumerate(itertools.permutations(KEYS)):
        seed = 71914 + rep
        rng = random.Random(seed)
        yield case("9.4k notes", seed, notes(rng), order, rng)


def correct(text, finish, expected):
    try:
        return finish == "stop" and json.loads(text) == expected
    except (ValueError, TypeError):
        return False


def report(rows):
    lines = ["## Attention retrieval", "",
             "| Input | Median prompt tokens | Exact | Median seconds |",
             "|---|---:|---:|---:|"]
    for label in dict.fromkeys(row["group"] for row in sorted(rows, key=lambda r: r["tokens"])):
        group = [row for row in rows if row["group"] == label]
        tokens = statistics.median(row["tokens"] for row in group)
        seconds = statistics.median(row["seconds"] for row in group)
        passed = sum(row["ok"] for row in group)
        lines.append(f"| {label} | {tokens:,.0f} | {passed}/{len(group)} | {seconds:.2f} |")
    failed = [str(row["seed"]) for row in rows if not row["ok"]]
    lines.extend(["", f"**{len(rows) - len(failed)}/{len(rows)} exact** on {rows[0]['model']}. "
                  "Each answer must return three references in order, null for the absent key "
                  "and a normal stop."])
    if failed:
        lines.append("Failed seeds include " + ", ".join(failed) + ".")
    return "\n".join(lines) + "\n"


def live(path):
    rows = []
    model, = request("/v1/models")["data"]
    for group, seed, prompt, expected in cases():
        status = request("/v1/status")
        if (status["service"] != "glimmer-rs" or not status["loaded"] or
                status["active_requests"] or status["waiting_requests"]):
            sys.exit("Incomplete retrieval run. Retry when the local Glimmer server is idle.")
        start = time.monotonic()
        response = request("/v1/chat/completions", {
            "model": model["id"], "seed": seed, "max_tokens": 512, "reasoning_effort": "low",
            "messages": [{"role": "user", "content": prompt}],
        })
        choice = response["choices"][0]
        text = choice["message"].get("content")
        finish = choice["finish_reason"]
        row = dict(group=group, seed=seed, model=model["id"],
                   tokens=response["usage"]["prompt_tokens"], seconds=round(time.monotonic() - start, 4),
                   expected=expected, answer=(text or "")[:180], finish=finish,
                   ok=correct(text, finish, expected))
        print(json.dumps(row), flush=True)
        rows.append(row)
    summary = report(rows)
    if path:
        path.write_text(summary, encoding="utf-8")
    print(summary, file=sys.stderr)
    return 0 if all(row["ok"] for row in rows) else 1


class RetrievalTest(unittest.TestCase):
    def test_cases(self):
        fixtures = list(cases())
        self.assertEqual(len({seed for _, seed, _, _ in fixtures}), 12)
        for _, _, prompt, expected in fixtures:
            markers = {}
            for line in prompt.splitlines():
                if line.startswith("Marker "):
                    _, key, _, value = line.split()
                    markers[key] = value
            self.assertEqual(set(markers), set(KEYS))
            self.assertEqual([markers.get(key) for key in QUERY], expected)

    def test_strict_scoring(self):
        expected = ["a", "b", None, "c"]
        text = json.dumps(expected)
        self.assertTrue(correct(text, "stop", expected))
        self.assertFalse(correct(text, "length", expected))
        for bad in (None, "", "[", '["b","a",null,"c"]', '["a","b","null","c"]', "answer " + text):
            self.assertFalse(correct(bad, "stop", expected))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Run 12 requests on localhost:8090")
    parser.add_argument("--report", type=Path, help="Write the Markdown summary of a complete live run")
    args = parser.parse_args()
    if args.live:
        sys.exit(live(args.report))
    if args.report:
        parser.error("--report requires --live")
    unittest.main(argv=sys.argv[:1])
