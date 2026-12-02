"""Minimal EDF+ reader (numpy only).

Reads the header, the signal channels (scaled to physical units) and the
"EDF Annotations" channel (time-stamped events such as T0/T1/T2 in the
PhysioNet motor imagery recordings).

Only what this project needs: it does not handle discontinuous EDF+D files,
and it assumes every record has the same layout (true for the PhysioNet files).
"""

import numpy as np

ANNOTATION_LABEL = "EDF Annotations"


class EdfError(ValueError):
    pass


def _field(raw, start, length):
    return raw[start:start + length].decode("ascii", errors="replace").strip()


def read_edf(path):
    """Return a dict: signals (n_ch, n_samples), labels, fs, duration, annotations.

    annotations is a list of (onset_seconds, duration_seconds, text).
    All signal channels must share one sampling rate.
    """
    with open(path, "rb") as f:
        raw = f.read()
    if len(raw) < 256:
        raise EdfError("file too short to be an EDF file")

    header_bytes = int(_field(raw, 184, 8))
    n_records = int(_field(raw, 236, 8))
    record_duration = float(_field(raw, 244, 8))
    ns = int(_field(raw, 252, 4))
    if ns < 1 or n_records < 1:
        raise EdfError("EDF header reports no signals or no records")

    off = 256
    labels = [_field(raw, off + i * 16, 16) for i in range(ns)]
    off += ns * 16
    off += ns * 80  # transducer
    off += ns * 8   # physical dimension
    phys_min = [float(_field(raw, off + i * 8, 8)) for i in range(ns)]
    off += ns * 8
    phys_max = [float(_field(raw, off + i * 8, 8)) for i in range(ns)]
    off += ns * 8
    dig_min = [float(_field(raw, off + i * 8, 8)) for i in range(ns)]
    off += ns * 8
    dig_max = [float(_field(raw, off + i * 8, 8)) for i in range(ns)]
    off += ns * 8
    off += ns * 80  # prefilter
    n_samp = [int(_field(raw, off + i * 8, 8)) for i in range(ns)]
    off += ns * 8
    off += ns * 32  # reserved

    if off != header_bytes:
        raise EdfError(f"header size mismatch: parsed {off}, header says {header_bytes}")

    rec_len = sum(n_samp)
    expected = header_bytes + n_records * rec_len * 2
    if len(raw) < expected:
        raise EdfError(f"file truncated: {len(raw)} bytes, expected {expected}")

    data = np.frombuffer(raw, dtype="<i2", count=n_records * rec_len, offset=header_bytes)
    data = data.reshape(n_records, rec_len)

    ann_idx = [i for i, l in enumerate(labels) if l == ANNOTATION_LABEL]
    sig_idx = [i for i in range(ns) if i not in ann_idx]
    if not sig_idx:
        raise EdfError("no signal channels found")
    rates = {n_samp[i] for i in sig_idx}
    if len(rates) != 1:
        raise EdfError("signal channels have different sampling rates")
    spr = rates.pop()  # samples per record per signal
    fs = spr / record_duration

    starts = np.cumsum([0] + n_samp)
    signals = np.empty((len(sig_idx), n_records * spr), dtype=np.float64)
    for out_i, i in enumerate(sig_idx):
        chunk = data[:, starts[i]:starts[i + 1]].astype(np.float64)
        digital_span = dig_max[i] - dig_min[i]
        if digital_span == 0:
            raise EdfError(f"channel {labels[i]} has zero digital range")
        gain = (phys_max[i] - phys_min[i]) / digital_span
        chunk = (chunk - dig_min[i]) * gain + phys_min[i]
        signals[out_i] = chunk.reshape(-1)

    annotations = []
    for i in ann_idx:
        for r in range(n_records):
            blob = data[r, starts[i]:starts[i + 1]].tobytes()
            annotations.extend(_parse_tals(blob))
    annotations.sort(key=lambda a: a[0])

    # PhysioNet labels carry trailing dots ("Fc5."), strip them
    clean = [labels[i].rstrip(".") for i in sig_idx]
    return {
        "signals": signals,
        "labels": clean,
        "fs": fs,
        "duration": n_records * record_duration,
        "annotations": annotations,
    }


def _parse_tals(blob):
    """Parse time-stamped annotation lists from one record's annotation bytes."""
    out = []
    for tal in blob.split(b"\x00"):
        if not tal or tal[0:1] not in (b"+", b"-"):
            continue
        parts = tal.split(b"\x14")
        head = parts[0]
        if b"\x15" in head:
            onset_s, dur_s = head.split(b"\x15", 1)
            duration = float(dur_s)
        else:
            onset_s, duration = head, 0.0
        onset = float(onset_s)
        for text in parts[1:]:
            text = text.decode("utf-8", errors="replace").strip()
            if text:
                out.append((onset, duration, text))
    return out
