"""Small L2-regularised logistic regression in numpy (no scikit-learn needed)."""

import numpy as np


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class LogisticRegression:
    """Features are standardised with the training set's mean and std.

    `l2` is the ridge strength on the weights (not the bias). It is fixed in
    advance, not tuned on test data. Fit with Newton's method.
    """

    def __init__(self, l2=1.0, n_iter=50):
        self.l2 = l2
        self.n_iter = n_iter

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ == 0] = 1.0
        Z = (X - self.mean_) / self.std_
        Z = np.hstack([Z, np.ones((len(Z), 1))])
        d = Z.shape[1]
        reg = self.l2 * np.eye(d)
        reg[-1, -1] = 0.0
        w = np.zeros(d)
        for _ in range(self.n_iter):
            p = _sigmoid(Z @ w)
            grad = Z.T @ (p - y) + reg @ w
            H = (Z * (p * (1 - p))[:, None]).T @ Z + reg + 1e-8 * np.eye(d)
            step = np.linalg.solve(H, grad)
            w -= step
            if np.abs(step).max() < 1e-8:
                break
        self.w_ = w
        return self

    def decision_function(self, X):
        Z = (np.asarray(X, dtype=float) - self.mean_) / self.std_
        return Z @ self.w_[:-1] + self.w_[-1]

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int)

    def score(self, X, y):
        return float((self.predict(X) == np.asarray(y)).mean())
