"""Build a prediction ledger and score both members of every locked pair."""
import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from kisko import LABELS, decision, order, parse, prompt

ROOT = Path(__file__).parent
DATA = ROOT / "data"

def load_pairs(path):
    rows = []
    with Path(path).open(newline="") as file:
        for number, source in enumerate(csv.DictReader(file, delimiter="\t"), 1):
            pair_id = f"{Path(path).stem}-{number:03}"
            if source["left_label"] == source["right_label"]:
                raise ValueError(f"Expected a decision change in {pair_id}.")
            # Alternate both display order and ordering of conversations across pairs.
            for side in (("left", "right") if number % 2 else ("right", "left")):
                flip = number % 4 in (0, 3)
                label = source[f"{side}_label"]
                row = {
                    "id": f"{pair_id}-{side}", "pair": pair_id, "family": pair_id,
                    "phenomenon": source["phenomenon"],
                    "a": source["b" if flip else "a"], "b": source["a" if flip else "b"],
                    "rider": source[f"{side}_rider"], "customer": source[f"{side}_customer"],
                    "label": {"A": "B", "B": "A"}.get(label, label) if flip else label,
                }
                if row["label"] not in LABELS:
                    raise ValueError(f"Invalid label in {row['id']}")
                prompt(row)
                rows.append(row)
    return rows

def load_train():
    return [json.loads(line) for line in (DATA / "train.jsonl").read_text().splitlines()]

def shortcut(row, reverse=False):
    matches = []
    for label, role in zip(("A", "B"), order(row, reverse), strict=True):
        for match in re.finditer(rf"(?<!\w){re.escape(role)}(?!\w)", row["customer"], re.I):
            matches.append((match.start(), label))
    return max(matches, default=(-1, "Q"))[1]

def text_features(row, reverse=False):
    # Normalize role labels in the body only. Sort alternatives by length for overlaps.
    roles = order(row, reverse)
    lookup = {role.casefold(): label for role, label in zip(roles, ("ROLE_A", "ROLE_B"), strict=True)}
    pattern = r"(?<!\w)(?:" + "|".join(re.escape(r) for r in sorted(roles, key=len, reverse=True)) + r")(?!\w)"
    body = f"rider: {row['rider']}\ncustomer: {row['customer']}"
    return re.sub(pattern, lambda match: lookup[match[0].casefold()], body, flags=re.I)

def cheap_classifier(rows):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    train = load_train()
    model = make_pipeline(TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2),
                          LogisticRegression(max_iter=500, random_state=2912))
    model.fit([text_features(row) for row in train], [row["label"] for row in train])
    return [list(model.predict([text_features(row, reverse) for row in rows]))
            for reverse in (False, True)]

def safe_ratio(a, b):
    return a / b if b else None

def pair_results(records, field):
    hits = defaultdict(list)
    for row in records:
        hits[row["pair"]].append(row[field] == row["label"])
    if any(len(values) != 2 for values in hits.values()):
        raise ValueError("Every evaluated pair must contain two predictions.")
    return {key: int(all(values)) for key, values in hits.items()}

def class_stats(records, field):
    confusion = {gold: dict.fromkeys((*LABELS, "invalid"), 0) for gold in LABELS}
    wrong = named = correct_named = possible_named = wrong_on_nonrecipient = 0
    for row in records:
        gold = row["label"]
        label = row[field] or "invalid"
        confusion[gold][label] += 1
        possible_named += gold in ("A", "B")
        if label in ("A", "B"):
            named += 1
            wrong += label != gold
            correct_named += label == gold
            wrong_on_nonrecipient += gold in ("H", "Q")
    recalls = {code: safe_ratio(confusion[code][code], sum(confusion[code].values())) for code in LABELS}
    f1 = [safe_ratio(2 * confusion[k][k], sum(confusion[k].values()) + sum(v[k] for v in confusion.values()))
          for k in LABELS]
    pairs = pair_results(records, field)
    return {
        "messages": len(records), "correct": sum(confusion[k][k] for k in LABELS),
        "pair_correct": sum(pairs.values()), "pairs": len(pairs),
        "macro_f1": sum(v or 0 for v in f1) / len(LABELS), "recall": recalls,
        "pairs_by_phenomenon": {
            phenomenon: {
                "correct": sum(scores.values()), "total": len(scores)
            } for phenomenon in sorted({row["phenomenon"] for row in records})
            for scores in [pair_results([row for row in records if row["phenomenon"] == phenomenon], field)]
        },
        "wrong_recipient_suggestions": wrong, "suggestions_when_hold_or_unclear": wrong_on_nonrecipient,
        "named_suggestions": named, "correct_named": correct_named, "possible_named": possible_named,
        "useful_coverage": safe_ratio(correct_named, possible_named),
        "wrong_per_suggestion": safe_ratio(wrong, named),
        "invalid": sum(values["invalid"] for values in confusion.values()), "confusion": confusion,
    }

def ledger(rows, outputs):
    normal, swapped = outputs
    records = []
    for row, first, second in zip(rows, normal, swapped, strict=True):
        checked, reason = decision(row, first, second)
        opposite = {"A": "B", "B": "A", "Q": "Q", "H": "H"}.get(parse(second))
        raw = parse(first)
        records.append({**row, "normal_raw": first, "swapped_raw": second,
                        "raw": raw, "swapped_normalized": opposite,
                        "checked": checked, "reason": reason,
                        "aligned": raw is not None and raw == opposite})
    return records

def summarize(records):
    wrong = lambda prediction, gold: prediction in ("A", "B") and prediction != gold
    return {field: class_stats(records, field) for field in ("raw", "checked")} | {
        "consistent": sum(r["aligned"] for r in records),
        "consistent_wrong_recipient": sum(r["aligned"] and wrong(r["raw"], r["label"]) for r in records),
        "wrong_suggestions_prevented": sum(wrong(r["raw"], r["label"]) and not wrong(r["checked"], r["label"]) for r in records),
        "correct_suggestions_suppressed": sum(r["raw"] == r["label"] and r["raw"] in ("A", "B")
                                             and r["checked"] != r["label"] for r in records),
    }

def compare(base, candidate):
    before = pair_results(base, "raw")
    after = pair_results(candidate, "raw")
    if before.keys() != after.keys():
        raise ValueError("Both models must see the same pairs.")
    delta = [after[pair] - before[pair] for pair in sorted(before)]
    rng = random.Random(2912)
    boot = sorted(100 * sum(rng.choices(delta, k=len(delta))) / len(delta) for _ in range(10000))
    return {"pair_lift_pp": 100 * sum(delta) / len(delta), "pairs_fixed": delta.count(1),
            "pairs_broken": delta.count(-1), "bootstrap_95_pp": [boot[250], boot[9749]]}

def eval_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", nargs="+", type=Path, default=[DATA / "core-pairs.tsv"])
    parser.add_argument("--output", type=Path, default=ROOT / "evidence")
    parser.add_argument("--base")
    parser.add_argument("--adapter")
    parser.add_argument("--candidate", help="Complete or merged model directory")
    args = parser.parse_args()
    if args.adapter and (not args.base or args.candidate):
        parser.error("--adapter needs --base and cannot be used with --candidate.")
    rows = [row for file in args.pairs for row in load_pairs(file)]
    if len({r["id"] for r in rows}) != len(rows):
        parser.error("Duplicate input pair file or pair ID.")
    systems = {
        "last_mention": ledger(rows, [[shortcut(row, rev) for row in rows] for rev in (False, True)]),
        "character_classifier": ledger(rows, cheap_classifier(rows)),
    }
    timing = {}
    if args.base or args.candidate:
        from model import infer
        if args.base:
            outputs, timing["base"] = infer(rows, args.base)
            systems["base"] = ledger(rows, outputs)
        if args.adapter or args.candidate:
            outputs, timing["adapted"] = infer(rows, args.candidate or args.base, args.adapter)
            systems["adapted"] = ledger(rows, outputs)
    scores = {model: summarize(records) for model, records in systems.items()}
    if {"base", "adapted"} <= systems.keys():
        scores["adapted_vs_base"] = compare(systems["base"], systems["adapted"])
    scores["runtime"] = timing
    args.output.mkdir(parents=True, exist_ok=True)
    for model, records in systems.items():
        target = args.output / f"{model}.jsonl"
        target.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    text = json.dumps(scores, indent=2)
    (args.output / "scores.json").write_text(text + "\n")
    print(text)

if __name__ == "__main__":
    eval_main()
