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
| Kisko local control | raw | 46/80 | 118/160 | 21 | 60/80 |
| Kisko local control | checked | 47/80 | 117/160 | 16 | 56/80 |

## Recipient order check

- Original Qwen avoided 46 wrong suggestions and suppressed 14 correct ones. In 32 cases both passes agreed on a wrong suggestion.
- Kisko local control avoided 5 wrong suggestions and suppressed 4 correct ones. In 16 cases both passes agreed on a wrong suggestion.

Raw paired difference was +43.8 percentage points (paired bootstrap 95% interval +32.5 to +55.0). The adaptation fixed 36 pairs and broke 1.

The local control uses PEFT and the original Kisko rows. AutoScientist did not produce this checkpoint.

Saved predictions and full slice counts accompany this report. These are tests of fictional conversations. Real delivery outcomes were outside the evaluation.
