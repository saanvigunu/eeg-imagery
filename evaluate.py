"""Honest evaluation of left-vs-right motor imagery on a fixed subject subset.

The subject subset (1-10), the epoch window (0.5-3.5 s after cue), the bands
and the regularisation are all fixed here before looking at any result. Nothing
is tuned on test folds.

  within-subject : stratified 5-fold CV inside each subject
  cross-subject  : leave-one-subject-out (train on 9 subjects, test on the 10th)
  shuffled labels: the same two evaluations with labels randomly permuted
                   within each subject. This should land near 50%.
"""

import json
import os
import sys

import numpy as np

from data import download, load_subject
from edf import read_edf
from features import log_band_features
from logreg import LogisticRegression

SUBJECTS = tuple(range(1, 11))
N_FOLDS = 5
L2 = 1.0
SEED = 0
FS = 160.0


def stratified_folds(y, n_folds, rng):
    folds = [[] for _ in range(n_folds)]
    for cls in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == cls))
        for i, j in enumerate(idx):
            folds[i % n_folds].append(j)
    return [np.array(sorted(f)) for f in folds]


def within_subject(F, y, rng):
    correct = 0
    for test in stratified_folds(y, N_FOLDS, rng):
        train = np.setdiff1d(np.arange(len(y)), test)
        model = LogisticRegression(l2=L2).fit(F[train], y[train])
        correct += int((model.predict(F[test]) == y[test]).sum())
    return correct / len(y)


def cross_subject(feats, labels):
    out = {}
    for s in feats:
        train = [t for t in feats if t != s]
        Xtr = np.concatenate([feats[t] for t in train])
        ytr = np.concatenate([labels[t] for t in train])
        model = LogisticRegression(l2=L2).fit(Xtr, ytr)
        out[s] = model.score(feats[s], labels[s])
    return out


# Second experiment, declared before it was run: only the three channels over
# the motor cortex (C3, Cz, C4). Indices into the 64-channel EEGMMIDB montage.
MOTOR_CHANNELS = (8, 10, 12)


def check_motor_channels(data_dir):
    """Confirm indices 8, 10, 12 really are C3, Cz, C4 in this dataset."""
    labels = [l.strip(".").upper() for l in read_edf(download(1, 4, data_dir))["labels"]]
    got = tuple(labels[i] for i in MOTOR_CHANNELS)
    if got != ("C3", "CZ", "C4"):
        raise SystemExit(f"unexpected channel labels at {MOTOR_CHANNELS}: {got}")


def run(data_dir, channels=None):
    feats, labels = {}, {}
    for s in SUBJECTS:
        X, y = load_subject(s, data_dir)
        if channels is not None:
            X = X[:, list(channels), :]
        feats[s] = log_band_features(X, FS)
        labels[s] = y
        print(f"subject {s}: {len(y)} epochs ({int((y == 0).sum())} left, {int((y == 1).sum())} right)", flush=True)

    rng = np.random.default_rng(SEED)
    within = {s: within_subject(feats[s], labels[s], rng) for s in SUBJECTS}
    cross = cross_subject(feats, labels)

    rng = np.random.default_rng(SEED + 1)
    shuf = {s: rng.permutation(labels[s]) for s in SUBJECTS}
    within_shuf = {s: within_subject(feats[s], shuf[s], rng) for s in SUBJECTS}
    cross_shuf = cross_subject(feats, shuf)

    n = {s: int(len(labels[s])) for s in SUBJECTS}
    total = sum(n.values())
    # chance level and majority-class share, so the numbers can be read honestly
    majority = sum(max((labels[s] == 0).sum(), (labels[s] == 1).sum()) for s in SUBJECTS) / total

    def mean(d):
        return float(np.mean(list(d.values())))

    return {
        "subjects": list(SUBJECTS), "epochs_per_subject": n, "total_epochs": total,
        "chance": 0.5, "majority_class_share": float(majority),
        "within_subject": {str(k): v for k, v in within.items()},
        "cross_subject": {str(k): v for k, v in cross.items()},
        "within_subject_shuffled": {str(k): v for k, v in within_shuf.items()},
        "cross_subject_shuffled": {str(k): v for k, v in cross_shuf.items()},
        "mean": {"within": mean(within), "cross": mean(cross),
                 "within_shuffled": mean(within_shuf), "cross_shuffled": mean(cross_shuf)},
        "settings": {"folds": N_FOLDS, "l2": L2, "seed": SEED, "window_s": [0.5, 3.5],
                     "bands_hz": {"mu": [8, 13], "beta": [13, 30]}},
    }


def to_markdown(r, title="Results (exactly as produced by `python evaluate.py`)"):
    lines = ["# " + title, "",
             f"Subjects {r['subjects'][0]}-{r['subjects'][-1]}, {r['total_epochs']} epochs total, "
             "left vs right fist imagery. Chance is 50%.", "",
             "| subject | epochs | within-subject | cross-subject | within (shuffled labels) | cross (shuffled labels) |",
             "| --- | --- | --- | --- | --- | --- |"]
    for s in r["subjects"]:
        k = str(s)
        lines.append(f"| {s} | {r['epochs_per_subject'][s]} | {r['within_subject'][k]:.1%} | "
                     f"{r['cross_subject'][k]:.1%} | {r['within_subject_shuffled'][k]:.1%} | "
                     f"{r['cross_subject_shuffled'][k]:.1%} |")
    m = r["mean"]
    lines.append(f"| mean | | {m['within']:.1%} | {m['cross']:.1%} | {m['within_shuffled']:.1%} | {m['cross_shuffled']:.1%} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    data_dir = args[0] if args else "data"
    if "--motor-channels" in sys.argv:
        check_motor_channels(data_dir)
        res = run(data_dir, channels=MOTOR_CHANNELS)
        res["channels"] = ["C3", "Cz", "C4"]
        stem = "results_motor_channels"
        title = "Results, motor-cortex channels only (C3, Cz, C4), exactly as produced by `python evaluate.py --motor-channels`"
    else:
        res = run(data_dir)
        stem, title = "results", "Results (exactly as produced by `python evaluate.py`)"
    with open(stem + ".json", "w") as f:
        json.dump(res, f, indent=2)
    with open(stem + ".md", "w") as f:
        f.write(to_markdown(res, title))
    print(to_markdown(res, title))
