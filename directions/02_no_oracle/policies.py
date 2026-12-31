"""
policies.py — parametric (non-symbolic) policies for oracle-free search.

Every policy exposes the two calls the task code already uses on formula trees:
    evaluate_batch(X (N, F)) -> (N,) scores   (argmax tasks: medium, Tetris)
    evaluate(x (F,)) -> float                  (Flappy: flap if > 0.5)
plus key() for fitness caching, so a CEM individual plugs into the same
play / score functions as an EML tree and is scored on exactly the same games.
"""
from __future__ import annotations

import hashlib

import numpy as np


class LinearPolicy:
    kind = 'linear'

    def __init__(self, theta, n_features):
        self.theta = np.asarray(theta, dtype=np.float64)
        self.F = n_features
        self.w = self.theta[:n_features]
        self.b = self.theta[n_features]

    @staticmethod
    def n_params(F):
        return F + 1

    @staticmethod
    def init_std(F):
        return np.ones(F + 1)

    def evaluate_batch(self, X, dtype=np.float64):
        return np.asarray(X, dtype=np.float64) @ self.w + self.b

    def evaluate(self, x):
        return float(np.dot(np.asarray(x, dtype=np.float64), self.w) + self.b)

    def key(self):
        return self.kind + hashlib.sha1(self.theta.tobytes()).hexdigest()

    def size(self):
        return int(np.count_nonzero(self.w)) + 1

    def describe(self):
        return ' + '.join(f'{v:.4g}*x{i}' for i, v in enumerate(self.w)) + f' + {self.b:.4g}'


class MLPPolicy:
    """F -> H tanh -> 1. A small neural policy searched without any oracle."""
    kind = 'mlp'
    H = 16

    def __init__(self, theta, n_features):
        self.theta = np.asarray(theta, dtype=np.float64)
        F, H = n_features, self.H
        self.F = F
        o = 0
        self.W1 = self.theta[o:o + F * H].reshape(F, H); o += F * H
        self.b1 = self.theta[o:o + H]; o += H
        self.w2 = self.theta[o:o + H]; o += H
        self.b2 = self.theta[o]

    @classmethod
    def n_params(cls, F):
        return F * cls.H + 2 * cls.H + 1

    @classmethod
    def init_std(cls, F):
        H = cls.H
        return np.r_[np.full(F * H, 1.0 / np.sqrt(F)), np.ones(H),
                     np.full(H, 1.0 / np.sqrt(H)), 1.0]

    def evaluate_batch(self, X, dtype=np.float64):
        X = np.asarray(X, dtype=np.float64)
        return np.tanh(X @ self.W1 + self.b1) @ self.w2 + self.b2

    def evaluate(self, x):
        return float(self.evaluate_batch(np.asarray(x, dtype=np.float64)[None])[0])

    def key(self):
        return self.kind + hashlib.sha1(self.theta.tobytes()).hexdigest()

    def size(self):
        return int(len(self.theta))

    def describe(self):
        return f'MLP {self.F}-{self.H}-1, {len(self.theta)} params'


POLICIES = {'linear': LinearPolicy, 'mlp': MLPPolicy}
