"""Score one answer. Every field must match: numbers exactly unless cases.json gives a tolerance, text by its letters and digits.

python3 bench/grade.py checks the grader against good and bad answers for every case.
"""
import json, re
from pathlib import Path


def parse(text):
    """The last JSON object in the reply, or None. Code fences and prose around it are fine."""
    for m in reversed(list(re.finditer(r"\{[^{}]*\}", text or ""))):
        try:
            return json.loads(m[0])
        except json.JSONDecodeError:
            pass


def field(got, want, tol):
    if want is None or isinstance(want, bool):
        return got is want
    if isinstance(want, (int, float)):
        return isinstance(got, (int, float)) and not isinstance(got, bool) and abs(got - want) <= tol
    plain = lambda s: re.sub(r"[\W_]", "", s.casefold())
    return isinstance(got, str) and plain(got) == plain(want)


def grade(case, text):
    """Returns (correct, the fields that were right, the parsed answer)."""
    answer = parse(text)
    if not isinstance(answer, dict):
        return False, [], None
    right = [k for k, want in case["gold"].items() if k in answer and field(answer[k], want, case["tol"].get(k, 0))]
    return len(right) == len(case["gold"]) and set(answer) == set(case["gold"]), right, answer


def check(cases):
    for c in cases:
        gold, ok = c["gold"], lambda a: grade(c, json.dumps(a))[0]
        assert ok(gold) and grade(c, f"Sure.\n```json\n{json.dumps(gold)}\n```")[0], c["id"]
        assert not any(map(ok, ({}, {k: None for k in gold} if any(v is not None for v in gold.values()) else {}, gold | {"extra": 1}))), c["id"]
        assert not grade(c, "")[0] and not grade(c, "I cannot tell.")[0]
        for k, v in gold.items():
            t = c["tol"].get(k, 0)
            if isinstance(v, bool) or v is None:
                wrong, right = [not v if v is not None else 1.0], []
            elif isinstance(v, (int, float)):
                wrong, right = [v + t + 1, v - t - 1, str(v), True], [v + t * .99, v - t * .99]
            else:
                wrong, right = [v + "x", v[:-1], None], [v.lower(), f" {v} "]
            assert not any(ok(gold | {k: w}) for w in wrong) and all(ok(gold | {k: r}) for r in right), (c["id"], k)


if __name__ == "__main__":
    cases = json.loads((Path(__file__).parent / "cases.json").read_text())
    check(cases)
    print(f"{len(cases)} cases: grader accepts every gold answer and rejects the wrong ones")
