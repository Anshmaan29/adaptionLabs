"""Build the original fictional training corpus. Evaluation items are authored separately."""
import csv
import hashlib
import itertools
import json
import random
from collections import Counter
from pathlib import Path

from kisko import prompt

DATA = Path(__file__).parent / "data"
ROLES = (
    "guard", "receptionist", "caretaker", "neighbour", "flatmate", "office assistant",
    "society secretary", "building manager", "shopkeeper", "janitor", "warden",
    "security supervisor",
)
# The recipient {x} is intended in every named family. {y} is the other role.
NAMED = [
    ("direct", "Kisko doon parcel?", "{x} ko de do."),
    ("direct", "Counter pe kaun receive karega?", "Please {x} ko handover kar do."),
    ("direct", "Receiver bata do.", "Parcel {x} ke liye hai. Unhi ko de dena."),
    ("negation", "Dono yahin hain.", "{x} ko dena, {y} ko mat dena."),
    ("negation", "Kisko pakdau?", "{y} ko mat dena, {x} ko dena."),
    ("negation", "{y} yahan pe hain. Unko de du?", "{y} ko nahi. {x} ko pakda do."),
    ("negation", "Yahan {x} aur {y} hain.", "Only {x} should take it. {y} ko mat dijiye."),
    ("antecedent", "Main {x} ko de du?", "Haan, unhi ko."),
    ("antecedent", "{x} pooch rahe hain parcel ke liye. De doon?", "Yes please, give it to them."),
    ("antecedent", "{y} ko handover karu?", "Nahi, dusre wale ko de do."),
    ("antecedent", "Suggested receiver {x} hai. Confirm?", "Ji bilkul, wahi sahi hai."),
    ("antecedent", "{y} theek rahenge?", "No. Give it to the other person on the list."),
    ("antecedent", "Aapne {x} bola tha. Abhi bhi unko doon?", "Haan same person."),
    ("correction", "{y} ka naam padha tha. Kisko doon?", "Pehle {y} bola tha. Ab {x} ko de do."),
    ("correction", "Deliver karu?", "{y} ko de dena. Sorry, {x} ko dena."),
    ("correction", "Recipient change hai kya?", "Change of plan, {x} will collect. Cancel the handoff to {y}."),
    ("quotation", "{y} said unko de du. Theek hai?", "Woh unki baat thi. Meri taraf se {x} ko de dijiye."),
    ("quotation", "Building mein delivery hai.", "'{y} ko de do' purana message tha. Please {x} ko dena."),
    ("correction", "Parcel neeche hai. Recipient?", "{x} ko de do. {y} ke paas rehne wali baat cancel."),
    ("quotation", "Main gate par hoon.", "{y} keh rahe the unke paas rakh do, par aap {x} ko dijiye."),
]
HOLD = [
    ("wait", "Kisko doon?", "Abhi ruk jao. Kisi ko bhi mat dena."),
    ("wait", "{x} ko de du?", "Wait please, main khud lene aa rahi hoon."),
    ("wait", "{y} parcel maang rahe hain.", "Abhi handover hold karo."),
    ("wait", "Dono saamne hain. Main de du?", "Please keep it with you for now."),
    ("wait", "Delivery abhi complete karu?", "Aaj kisi ko nahi. Kal reschedule karna."),
    ("wait", "{x} ke paas rakh du ya {y} ke paas?", "Kahin mat rakho, main 2 min mein neeche aata hoon."),
    ("wait", "Purana note {x} ka hai.", "Naya update, abhi wait karo. Baad mein {x} ko dungi."),
    ("wait", "Abhi parcel ready hai.", "Don't leave it with anyone. Main hi receive karunga."),
    ("wait", "{x} yahin hain.", "Unko bhi nahi. Kisi ko mat dijiye jab tak main na bolun."),
    ("wait", "{y} lena chahte hain.", "Roko please. Handover nahi karna abhi."),
]
CLARIFY = [
    ("refusal", "{x} ko de du?", "Nahin, {x} ko mat dena."),
    ("condition", "Receiver kaun?", "Agar {x} kahin mil jaaye toh unko de dena."),
    ("unclear", "Kaun receive karega?", "Jo maine kal naam bataya tha."),
    ("condition", "Parcel kisko doon?", "Agar {y} duty pe hain toh unko de do."),
    ("unclear", "{x} bhi hain, {y} bhi. Kisko?", "Haan unhi ko de dijiye."),
    ("unknown", "Exactly kisko doon?", "Jo electrician aaya tha uske haath bhej do."),
    ("unclear", "{x} aur {y}, dono available.", "Shayad {x}. Actually confirm nahi hai."),
    ("conflict", "Handover kis ke naam karu?", "Mujhe {x} aur {y} dono ke naam bol rahe hain, pata nahi."),
    ("quotation", "{x} ke paas chhodu?", "{x} bol rahe the de do. Mujhe kya pata."),
    ("refusal", "At gate, {y} ko parcel de du?", "{y} ko nahi, baaki mujhe nahi pata."),
]

def build():
    rows = []
    pairs = list(itertools.permutations(ROLES, 2))
    rng = random.Random(2912)
    for block, templates in (("named", NAMED), ("hold", HOLD), ("clarify", CLARIFY)):
        for idx, (phenomenon, rider, reply) in enumerate(templates):
            family = f"train-{block}-{idx+1:02}"
            # Each chat is rendered once per order, holding recipient identity fixed.
            for x, y in rng.sample(pairs, 16):
                for reverse in (False, True):
                    a, b = (y, x) if reverse else (x, y)
                    row = {
                        "id": f"train-{len(rows)+1:04}", "family": family, "split": "train",
                        "phenomenon": phenomenon, "a": a, "b": b,
                        "rider": rider.format(x=x, y=y), "customer": reply.format(x=x, y=y),
                        "label": {"named": "B" if reverse else "A", "hold": "H", "clarify": "Q"}[block],
                        "provenance": "original synthetic construction, expanded by role substitution",
                    }
                    rows.append(row)
    rng.shuffle(rows)
    return rows

def unique(rows):
    by_input = {}
    for row in rows:
        key = prompt(row).casefold()
        previous = by_input.get(key)
        if previous is not None:
            if previous["label"] != row["label"]:
                raise ValueError(f"Conflicting labels for {row['id']} and {previous['id']}")
            continue
        by_input[key] = row
    return list(by_input.values())

if __name__ == "__main__":
    rows = unique(build())
    if len(rows) < 1000:
        raise ValueError("Insufficient unique examples for AutoScientist.")
    DATA.mkdir(exist_ok=True)
    with (DATA / "train.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    # Extra columns are available to audit in Visualize and excluded from training mapping.
    target = DATA / "kisko-training.csv"
    with target.open("w", newline="") as f:
        writer = csv.DictWriter(f, ["prompt", "completion", "row_id", "family", "phenomenon"])
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(prompt=prompt(row), completion=row["label"], row_id=row["id"],
                                 family=row["family"], phenomenon=row["phenomenon"]))
    audit = {
        "seed": 2912, "rows": len(rows), "families": len({r["family"] for r in rows}),
        "labels": dict(sorted(Counter(r["label"] for r in rows).items())),
        "csv_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
    }
    (DATA / "training-manifest.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))
