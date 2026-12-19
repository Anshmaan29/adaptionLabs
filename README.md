# Kisko? Can one word change who gets the parcel?

- **“Guard ko mat dena, receptionist ko dena.”** → Receptionist
- **“Guard ko dena, receptionist ko mat dena.”** → Guard

Kisko is a research prototype for interpreting short Hinglish parcel handoff instructions. It returns the intended recipient, asks for clarification, or shows an explicit request to wait. It checks the result again with the names reversed on the rider’s screen. If the two decisions disagree, it asks for clarification. A hold from either pass sends the rider to review.

The benchmark measures two different behaviors. Changing the instruction should change the decision. Changing the order of the names on screen should preserve the decision.

## Measured improvement

The local PEFT control got **46 of 80** held-out pairs right in one pass. The original Qwen model got **11 of 80**, a difference of **43.75 percentage points**. Both halves of a pair must be correct. The local control made 21 wrong named suggestions, down from 78 for the original, and retained 60 of 80 clear named recipients. The original identified 62 of 80. The recipient order check reduced wrong named suggestions from 21 to 16 and useful coverage from 60 to 56 on the local control.

The complete merged checkpoint was reloaded independently and scored **47 of 80** pairs. Its raw and reversed outputs matched the adapter on 159 of 160 conversations. See the [merged evaluation](evidence/merged-scores.json).

The corpus was imported into Adaption and audited with Blueprint and Visualize. The weights behind the measured result were trained locally with PEFT on the original synthetic rows. The AutoScientist run was not verified. The [local adapter release](https://github.com/Anshmaan29/adaptionLabs/releases/tag/kisko-local-v1) pins the original base and includes SHA-256 checksums.

## Try the benchmark

Open [the standalone judge view](demo/index.html) in a browser to inspect the recorded pairs. Download the HTML file before opening it from GitHub. For live local inference, open [the judge notebook](Kisko.ipynb) next to this README. It displays the stored evaluation and lets you inspect both predictions for any pair. With model files loaded, it can run a new chat. Python 3.11 was used in development.

```sh
python3 check.py
python3 -m pip install -r requirements.txt
python3 evaluate.py --pairs data/core-pairs.tsv data/extended-pairs.tsv --base /path/to/base
python3 evaluate.py --pairs data/core-pairs.tsv data/extended-pairs.tsv --base /path/to/base --adapter /path/to/adapter
```

Pass `--candidate /path/to/merged` if evaluating a full checkpoint. Use `--output` to preserve the checked-in results. The original checkpoint was [Qwen3.5‑0.8B at revision 2fc0636](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17). It contains a vision backbone, but Kisko uses text only.

Train the local control with `python3 train_local.py /path/to/base /new/adapter --steps 260 --batch-size 2`. Export full weights with `python3 export_model.py /path/to/base /path/to/adapter /new/model`.

## Data and reproducibility

- **Training** uses 1,262 unique synthetic instruction rows from 40 authored constructions. Role substitution and both menu orders produce variants. Exact input deduplication removed 18 rows. The labels are A 320, B 320, H 308 and Q 314. `build_data.py` recreates the dataset and source manifest.
- **Testing** uses 80 separately written contrast pairs, or 160 conversations. Each pair changes the correct decision. There are 40 messages per label. The development set has 10 separate conversations and is excluded from the reported test. The challenge fixtures in the opening are separate examples.
- **Measures** include exact pair accuracy, per-message accuracy, wrong suggestions, useful coverage, label recall and sensitivity to recipient order. A pair counts only when both conversations are answered correctly. The raw predictions in `evidence/` allow independent scoring.
- **Limitations** include simulated conversations, two pre-specified recipients and Romanized Hindi mixed with English. There is no field validation. The model cannot verify identities, establish customer consent, recognize all regional phrasing or replace carrier policy. Consistent outputs can still identify the wrong person.
- **Related work** includes [HingBERT](https://arxiv.org/abs/2204.08398) for Hindi-English NLP and [CheckList](https://aclanthology.org/2020.acl-main.442/) for behavioral tests. Kisko's dataset and code were created for the challenge with AI assistance.

See [measured results](evidence/RESULTS.md) and [Adaption notes](evidence/adaption.md).
