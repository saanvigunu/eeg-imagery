# eeg-imagery

Can you tell, from scalp EEG alone, whether someone is imagining clenching their left fist or their right fist? This repo is my attempt at that with real data, a small hand-written pipeline, and an honest evaluation. **The short answer from this run: no. Accuracy stays near chance (50%).** I'm publishing it anyway because the pipeline, the controls and the numbers are real.

## Data

[EEG Motor Movement/Imagery Dataset](https://physionet.org/content/eegmmidb/1.0.0/) (PhysioNet, v1.0.0): Schalk, G. et al. (2009), doi [10.13026/C28G6P](https://doi.org/10.13026/C28G6P). 109 volunteers, 64 channels, 160 Hz, EDF+ files. I use the imagery runs 4, 8 and 12 (imagine opening and closing the left or right fist). Annotation T1 = left, T2 = right.

**Fixed in advance:** subjects 1 to 10 only, a window of 0.5 to 3.5 s after each cue, 45 epochs per subject (450 total). I picked these before running anything and did not change them after seeing results.

## Method

1. `edf.py`: a small EDF+ reader (numpy only) that scales signals to physical units and reads the annotations.
2. `data.py`: downloads recordings and cuts labeled epochs.
3. `features.py`: log band power in mu (8-13 Hz) and beta (13-30 Hz), per channel.
4. `logreg.py`: L2 logistic regression in numpy; the regularisation strength is fixed, not tuned.
5. `evaluate.py`: within-subject (stratified 5-fold inside each subject), cross-subject (leave-one-subject-out), and the same two with **shuffled labels** as a control. A working pipeline should beat the shuffled control by a clear margin.

## Results (chance = 50%)

Means over subjects 1-10. Per-subject tables are in `results.md` and `results_motor_channels.md`.

| features | within-subject | cross-subject | within, shuffled labels | cross, shuffled labels |
| --- | --- | --- | --- | --- |
| all 64 channels (first run) | 52.9% | 52.0% | 53.1% | 51.3% |
| C3, Cz, C4 only (second run) | 52.9% | 52.9% | 53.6% | 53.1% |

The second run uses only the three channels over the motor cortex. I decided on it before running it (the commit that adds `--motor-channels` says so) and I report it next to the first run, not instead of it.

**Reading:** both runs sit at about 52-53%, and the shuffled-label controls land in the same place. So there is no detectable signal here. Single subjects go up and down (subject 7 reaches 71-78% within-subject in both runs), but with 45 epochs a subject, that spread is what noise looks like, and the shuffled controls swing just as much.

## Limitations

- Only 10 of 109 subjects and 45 epochs per subject. Small samples make any single accuracy number noisy.
- Simple features (band power) and a linear classifier. Standard motor-imagery methods such as common spatial patterns usually do better; I did not implement them.
- No artifact removal, no per-subject tuning, no hyperparameter search. That is on purpose (nothing tuned on test data), but it also limits accuracy.
- Public research data from healthy volunteers. This is a learning project, with no clinical or brain-computer-interface claims.
- A near-chance result here says this pipeline did not find signal in this subset. It does not say left/right imagery cannot be decoded.

## Run it

```
pip install -r requirements.txt
python evaluate.py data                    # first run, writes results.md / results.json
python evaluate.py data --motor-channels   # second run, writes results_motor_channels.*
python -m unittest -q test_pipeline test_features
```

The first run downloads about 30 recordings from PhysioNet into `data/` (roughly 75 MB). Evaluation is seeded, so reruns reproduce the same numbers.
