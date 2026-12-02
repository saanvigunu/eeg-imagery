"""Download PhysioNet EEGMMIDB recordings and cut them into labeled epochs.

Task used here: imagined left fist vs imagined right fist.
In the dataset, runs 4, 8 and 12 are the motor imagery runs with a left/right
target. Annotation T1 marks a left-fist cue onset, T2 a right-fist cue onset,
T0 is rest (not used as a class here).

Dataset: Schalk, G. (2009). EEG Motor Movement/Imagery Dataset, v1.0.0,
PhysioNet. https://doi.org/10.13026/C28G6P
"""

import os
import urllib.request

import numpy as np

from edf import read_edf

BASE_URL = "https://physionet.org/files/eegmmidb/1.0.0"
IMAGERY_RUNS = (4, 8, 12)
LABELS = {"T1": 0, "T2": 1}  # 0 = left fist imagery, 1 = right fist imagery
CLASS_NAMES = ("left", "right")


def record_name(subject, run):
    return f"S{subject:03d}R{run:02d}.edf"


def download(subject, run, dest_dir):
    """Download one recording if it is not already there. Returns the local path."""
    name = record_name(subject, run)
    path = os.path.join(dest_dir, name)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    os.makedirs(dest_dir, exist_ok=True)
    url = f"{BASE_URL}/S{subject:03d}/{name}"
    tmp = path + ".part"
    with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as out:
        out.write(resp.read())
    os.replace(tmp, path)
    return path


def extract_epochs(recording, tmin=0.5, tmax=3.5):
    """Cut labeled epochs from a parsed recording.

    For every T1/T2 annotation, take samples from onset+tmin to onset+tmax
    seconds. Epochs that would run past the end of the recording are dropped
    (and counted in the returned info).

    Returns (X, y, info): X is (n_epochs, n_channels, n_samples), y is 0/1.
    """
    if tmax <= tmin:
        raise ValueError("tmax must be greater than tmin")
    fs = recording["fs"]
    signals = recording["signals"]
    n_total = signals.shape[1]
    n_samp = int(round((tmax - tmin) * fs))

    epochs, labels = [], []
    dropped = 0
    for onset, _dur, text in recording["annotations"]:
        if text not in LABELS:
            continue
        start = int(round((onset + tmin) * fs))
        if start < 0 or start + n_samp > n_total:
            dropped += 1
            continue
        epochs.append(signals[:, start:start + n_samp])
        labels.append(LABELS[text])

    if epochs:
        X = np.stack(epochs)
    else:
        X = np.empty((0, signals.shape[0], n_samp))
    y = np.array(labels, dtype=int)
    return X, y, {"dropped": dropped, "fs": fs, "n_samples": n_samp}


def load_subject(subject, data_dir, runs=IMAGERY_RUNS, tmin=0.5, tmax=3.5):
    """Download (if needed) and epoch every requested run for one subject."""
    Xs, ys = [], []
    for run in runs:
        rec = read_edf(download(subject, run, data_dir))
        X, y, _ = extract_epochs(rec, tmin=tmin, tmax=tmax)
        Xs.append(X)
        ys.append(y)
    return np.concatenate(Xs), np.concatenate(ys)
