"""Validate the contrasts, split boundaries, and scoring contracts without Torch."""
import hashlib
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

from evaluate import DATA, load_pairs, load_train, pair_results, text_features
from kisko import decision, parse, prompt

def main():
    expected = {"scope": 6, "antecedent": 6, "recipient-hold": 8,
                "recipient-clarify": 8, "hold-clarify": 12}
    train = load_train()
    core_path = DATA / "core-pairs.tsv"
    extended_path = DATA / "extended-pairs.tsv"
    dev_path = DATA / "dev-pairs.tsv"
    core, extended, dev = [load_pairs(path) for path in (core_path, extended_path, dev_path)]
    assert len(train) >= 1000 and len({r["family"] for r in train}) == 40
    for half in (core, extended):
        assert Counter(r["phenomenon"] for r in half) == {kind: 2 * n for kind, n in expected.items()}
        assert Counter(r["label"] for r in half)["H"] == 20
        assert Counter(r["label"] for r in half)["Q"] == 20
    # Detect exact duplicates even after swapping menu order or anonymizing the roles.
    groups = (train, core + extended, dev)
    for left, right in combinations(groups, 2):
        for match in (prompt, text_features):
            left_keys = {match(r, rev).casefold() for r in left for rev in (False, True)}
            right_keys = {match(r, rev).casefold() for r in right for rev in (False, True)}
            assert not left_keys & right_keys, f"Cross-split overlap in {match.__name__}"
    assert len({r["id"] for r in core + extended}) == 160
    row = dict(a="guard", b="receptionist", rider="Kisko doon?", customer="Guard ko de do.")
    assert "A = guard" in prompt(row) and "A = receptionist" in prompt(row, True)
    assert decision(row, "A", "B")[0] == "A"
    assert decision(row, "B", "A")[0] == "B"
    assert decision(row, "A", "A")[0] == "Q"
    assert decision(row, "A", "H")[0] == "H"
    assert decision(row, "A.", "B")[0] == "Q"
    assert parse(" Q\n") == "Q" and parse("A or B") is None
    assert pair_results([{"pair": "x", "label": "A", "raw": "A"},
                         {"pair": "x", "label": "B", "raw": None}], "raw") == {"x": 0}
    for bad in (dict(row, a=" receptionist "), dict(row, rider=" ")):
        try:
            prompt(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid input passed validation")
    manifest = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (core_path, extended_path, dev_path)}
    print(json.dumps({"rows": len(core + extended), "pairs": len(core + extended) // 2,
                      "labels": dict(Counter(r["label"] for r in core + extended)),
                      "sha256": manifest}, indent=2))

if __name__ == "__main__":
    main()
