"""Render the measured score ledger as a short reader-facing report."""
import json
from pathlib import Path

here = Path(__file__).parent
scores = json.loads((here / "scores.json").read_text())
labels = {"last_mention": "Last mention", "character_classifier": "Character n-grams",
          "base": "Original Qwen", "adapted": scores.get("training", {}).get("label", "Adapted model")}
lines = [
    "# Kisko Pairs evaluation", "",
    "Each pair earns a point when both conversations match the expected decision. "
    "Useful coverage counts correctly identified recipients over clear recipient requests.", "",
    "| Model | Mode | Correct pairs | Correct messages | Wrong named suggestions | Useful coverage |",
    "|---|---|---:|---:|---:|---:|",
]
for system, name in labels.items():
    if system not in scores:
        continue
    for mode in ("raw", "checked"):
        row = scores[system][mode]
        lines.append(f"| {name} | {mode} | {row['pair_correct']}/{row['pairs']} | "
                     f"{row['correct']}/{row['messages']} | {row['wrong_recipient_suggestions']} | "
                     f"{row['correct_named']}/{row['possible_named']} |")
lines.extend(["", "## Recipient order check", ""])
for system in ("base", "adapted"):
    if system not in scores:
        continue
    x = scores[system]
    lines.append(f"- {labels[system]} avoided {x['wrong_suggestions_prevented']} wrong suggestions "
                 f"and suppressed {x['correct_suggestions_suppressed']} correct ones. "
                 f"In {x['consistent_wrong_recipient']} cases both passes agreed on a wrong suggestion.")
if "adapted_vs_base" in scores:
    x = scores["adapted_vs_base"]
    lo, hi = x["bootstrap_95_pp"]
    lines.extend(["", f"Raw paired difference was {x['pair_lift_pp']:+.1f} percentage points "
                  f"(paired bootstrap 95% interval {lo:+.1f} to {hi:+.1f}). "
                  f"The adaptation fixed {x['pairs_fixed']} pairs and broke {x['pairs_broken']}."])
else:
    lines.extend(["", "The adapted checkpoint has not been scored. These results establish the comparison baselines."])
if scores.get("training", {}).get("source") == "local_peft":
    lines.extend(["", "The local control uses PEFT and the original Kisko rows. AutoScientist did not produce this checkpoint."])
lines.extend(["", "Saved predictions and full slice counts accompany this report. "
              "These are tests of fictional conversations. Real delivery outcomes were outside the evaluation.", ""])
(here / "RESULTS.md").write_text("\n".join(lines))
