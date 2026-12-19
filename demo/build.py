"""Embed the checked-in prediction ledger in a portable HTML file."""
import json
from pathlib import Path

here = Path(__file__).parent
evidence = here.parent / "evidence"
models = {}
for name in ("base", "adapted", "character_classifier", "last_mention"):
    path = evidence / f"{name}.jsonl"
    if path.exists():
        models[name] = [json.loads(line) for line in path.read_text().splitlines()]
if not models:
    raise SystemExit("Run evaluate.py before building the recorded-results inspector.")
bundle = json.dumps({"models": models, "scores": json.loads((evidence / "scores.json").read_text())},
                    ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
template = (here / "template.html").read_text()
(here / "index.html").write_text(template.replace("__EVIDENCE__", bundle))
