"""Tests for the EEG pipeline. Run: python3 -m unittest -v

Uses a small synthetic EDF+ file written by the test itself, so no network and
no downloads are needed.
"""

import os
import tempfile
import unittest

import numpy as np

import data
from edf import EdfError, read_edf


def _pad(text, n):
    return str(text).ljust(n)[:n].encode("ascii")


def write_synthetic_edf(path, signals, fs, annotations, record_duration=1.0):
    """Write a minimal EDF+ file. signals: (n_ch, n_samples), integer-valued.

    Physical range is set to equal the digital range (gain 1), so reading the
    file back should return exactly the numbers we put in.
    """
    n_ch, n_total = signals.shape
    spr = int(fs * record_duration)
    assert n_total % spr == 0
    n_rec = n_total // spr
    ann_samples = 60  # int16 slots per record for the annotation channel
    labels = [f"Ch{i}." for i in range(n_ch)] + ["EDF Annotations"]
    ns = n_ch + 1

    hdr = b""
    hdr += _pad("0", 8) + _pad("X", 80) + _pad("X", 80)
    hdr += _pad("01.01.00", 8) + _pad("00.00.00", 8)
    hdr += _pad(256 + ns * 256, 8) + _pad("EDF+C", 44)
    hdr += _pad(n_rec, 8) + _pad(record_duration, 8) + _pad(ns, 4)
    hdr += b"".join(_pad(l, 16) for l in labels)
    hdr += b"".join(_pad("", 80) for _ in range(ns))
    hdr += b"".join(_pad("uV" if i < n_ch else "", 8) for i in range(ns))
    hdr += b"".join(_pad(-32768, 8) for _ in range(ns))
    hdr += b"".join(_pad(32767, 8) for _ in range(ns))
    hdr += b"".join(_pad(-32768, 8) for _ in range(ns))
    hdr += b"".join(_pad(32767, 8) for _ in range(ns))
    hdr += b"".join(_pad("", 80) for _ in range(ns))
    hdr += b"".join(_pad(spr if i < n_ch else ann_samples, 8) for i in range(ns))
    hdr += b"".join(_pad("", 32) for _ in range(ns))

    body = bytearray()
    for r in range(n_rec):
        for c in range(n_ch):
            chunk = signals[c, r * spr:(r + 1) * spr].astype("<i2")
            body += chunk.tobytes()
        tal = f"+{r * record_duration}".encode() + b"\x14\x14\x00"
        for onset, dur, text in annotations:
            if r * record_duration <= onset < (r + 1) * record_duration:
                tal += f"+{onset}".encode() + b"\x15" + f"{dur}".encode() + b"\x14" + text.encode() + b"\x14\x00"
        tal = tal.ljust(ann_samples * 2, b"\x00")
        body += tal

    with open(path, "wb") as f:
        f.write(hdr + bytes(body))


class EdfReaderTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.tmp.name, "synthetic.edf")
        rng = np.random.default_rng(0)
        self.signals = rng.integers(-500, 500, size=(3, 160 * 20))
        self.annotations = [(0.0, 4.0, "T0"), (4.0, 4.0, "T1"), (8.0, 4.0, "T2")]
        write_synthetic_edf(self.path, self.signals, 160, self.annotations)

    def tearDown(self):
        self.tmp.cleanup()

    def test_reads_shape_rate_and_labels(self):
        rec = read_edf(self.path)
        self.assertEqual(rec["signals"].shape, (3, 3200))
        self.assertEqual(rec["fs"], 160.0)
        self.assertEqual(rec["labels"], ["Ch0", "Ch1", "Ch2"])
        self.assertEqual(rec["duration"], 20.0)

    def test_signal_values_round_trip_exactly(self):
        rec = read_edf(self.path)
        self.assertTrue(np.allclose(rec["signals"], self.signals))

    def test_annotations_parsed_in_order(self):
        rec = read_edf(self.path)
        texts = [a[2] for a in rec["annotations"]]
        self.assertEqual(texts, ["T0", "T1", "T2"])
        self.assertEqual(rec["annotations"][1][0], 4.0)
        self.assertEqual(rec["annotations"][1][1], 4.0)

    def test_truncated_file_is_rejected(self):
        with open(self.path, "rb") as f:
            raw = f.read()
        bad = os.path.join(self.tmp.name, "bad.edf")
        with open(bad, "wb") as f:
            f.write(raw[:-1000])
        with self.assertRaises(EdfError):
            read_edf(bad)

    def test_tiny_file_is_rejected(self):
        bad = os.path.join(self.tmp.name, "tiny.edf")
        with open(bad, "wb") as f:
            f.write(b"0" * 100)
        with self.assertRaises(EdfError):
            read_edf(bad)


class EpochTest(unittest.TestCase):
    def make_recording(self, annotations, seconds=20, n_ch=2):
        fs = 160.0
        n = int(seconds * fs)
        # channel 0 is a ramp so we can tell exactly which samples were cut
        sig = np.zeros((n_ch, n))
        sig[0] = np.arange(n)
        return {"signals": sig, "labels": [f"C{i}" for i in range(n_ch)],
                "fs": fs, "duration": seconds, "annotations": annotations}

    def test_epoch_window_matches_onset_and_tmin(self):
        rec = self.make_recording([(4.0, 4.0, "T1")])
        X, y, info = data.extract_epochs(rec, tmin=0.5, tmax=3.5)
        self.assertEqual(X.shape, (1, 2, 480))
        # starts at (4.0 + 0.5) * 160 = 720
        self.assertEqual(X[0, 0, 0], 720)
        self.assertEqual(X[0, 0, -1], 720 + 479)

    def test_labels_map_t1_left_t2_right_and_skip_rest(self):
        rec = self.make_recording([(0.0, 4.0, "T0"), (4.0, 4.0, "T1"), (8.0, 4.0, "T2")])
        X, y, _ = data.extract_epochs(rec)
        self.assertEqual(y.tolist(), [0, 1])
        self.assertEqual(data.CLASS_NAMES, ("left", "right"))

    def test_epoch_past_end_is_dropped_and_counted(self):
        rec = self.make_recording([(4.0, 4.0, "T1"), (18.0, 4.0, "T2")], seconds=20)
        X, y, info = data.extract_epochs(rec)
        self.assertEqual(len(y), 1)
        self.assertEqual(info["dropped"], 1)

    def test_no_events_gives_empty_arrays(self):
        rec = self.make_recording([(0.0, 4.0, "T0")])
        X, y, _ = data.extract_epochs(rec)
        self.assertEqual(X.shape[0], 0)
        self.assertEqual(len(y), 0)

    def test_bad_window_rejected(self):
        rec = self.make_recording([(4.0, 4.0, "T1")])
        with self.assertRaises(ValueError):
            data.extract_epochs(rec, tmin=2.0, tmax=1.0)


class NamingTest(unittest.TestCase):
    def test_record_name_zero_pads(self):
        self.assertEqual(data.record_name(1, 4), "S001R04.edf")
        self.assertEqual(data.record_name(42, 12), "S042R12.edf")

    def test_imagery_runs_are_4_8_12(self):
        self.assertEqual(data.IMAGERY_RUNS, (4, 8, 12))


if __name__ == "__main__":
    unittest.main()
