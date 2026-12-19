# Kisko Pairs evaluation

Each pair earns a point when both conversations match the expected decision. Useful coverage counts correctly identified recipients over clear recipient requests.

| Model | Mode | Correct pairs | Correct messages | Wrong named suggestions | Useful coverage |
|---|---|---:|---:|---:|---:|
| Last mention | raw | 10/80 | 62/160 | 33 | 39/80 |
| Last mention | checked | 10/80 | 62/160 | 33 | 39/80 |
| Character n-grams | raw | 30/80 | 100/160 | 42 | 56/80 |
| Character n-grams | checked | 36/80 | 100/160 | 19 | 47/80 |
| Original Qwen | raw | 11/80 | 76/160 | 78 | 62/80 |
| Original Qwen | checked | 20/80 | 77/160 | 32 | 48/80 |

## Recipient order check

- Original Qwen avoided 46 wrong suggestions and suppressed 14 correct ones. In 32 cases both passes agreed on a wrong suggestion.

The adapted checkpoint has not been scored. These results establish the comparison baselines.

Saved predictions and full slice counts accompany this report. These are tests of fictional conversations. Real delivery outcomes were outside the evaluation.
