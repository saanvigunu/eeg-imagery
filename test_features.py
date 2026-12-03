import unittest

import numpy as np

from features import MU, BETA, band_power, log_band_features
from logreg import LogisticRegression

FS = 160.0


def sine(freq, n=480, amp=1.0, phase=0.0):
    t = np.arange(n) / FS
    return amp * np.sin(2 * np.pi * freq * t + phase)


class BandPowerTests(unittest.TestCase):
    def test_10hz_sine_lands_in_mu_not_beta(self):
        X = sine(10)[None, None, :]
        self.assertGreater(band_power(X, FS, MU)[0, 0], 50 * band_power(X, FS, BETA)[0, 0])

    def test_20hz_sine_lands_in_beta_not_mu(self):
        X = sine(20)[None, None, :]
        self.assertGreater(band_power(X, FS, BETA)[0, 0], 50 * band_power(X, FS, MU)[0, 0])

    def test_power_scales_with_amplitude_squared(self):
        a = band_power(sine(10)[None, None, :], FS, MU)[0, 0]
        b = band_power(sine(10, amp=3.0)[None, None, :], FS, MU)[0, 0]
        self.assertAlmostEqual(b / a, 9.0, places=3)

    def test_dc_offset_is_ignored(self):
        a = band_power(sine(10)[None, None, :], FS, MU)[0, 0]
        b = band_power((sine(10) + 100.0)[None, None, :], FS, MU)[0, 0]
        self.assertAlmostEqual(a, b, places=6)

    def test_feature_shape(self):
        X = np.random.default_rng(0).normal(size=(4, 6, 480))
        self.assertEqual(log_band_features(X, FS).shape, (4, 12))


class LogisticRegressionTests(unittest.TestCase):
    def test_separable_data_is_learned(self):
        rng = np.random.default_rng(1)
        X = np.vstack([rng.normal(-2, 1, (50, 3)), rng.normal(2, 1, (50, 3))])
        y = np.array([0] * 50 + [1] * 50)
        self.assertGreater(LogisticRegression().fit(X, y).score(X, y), 0.95)

    def test_random_labels_do_not_generalise(self):
        rng = np.random.default_rng(2)
        X = rng.normal(size=(400, 5))
        y = rng.integers(0, 2, 400)
        model = LogisticRegression().fit(X[:200], y[:200])
        self.assertLess(abs(model.score(X[200:], y[200:]) - 0.5), 0.12)


if __name__ == "__main__":
    unittest.main()
