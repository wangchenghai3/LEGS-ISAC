"""Minimal NumPy MLP with Adam, used as the hypothesis scorer (no torch needed)."""

import numpy as np


class MLP:
    def __init__(self, n_in, hidden=(64, 64), seed=0, lr=3e-3, l2=1e-4, dropout=0.0):
        rng = np.random.default_rng(seed)
        self.sizes = [n_in, *hidden, 1]
        self.W, self.b = [], []
        for i in range(len(self.sizes) - 1):
            fan_in = self.sizes[i]
            self.W.append(rng.normal(0, np.sqrt(2.0 / fan_in), (self.sizes[i], self.sizes[i + 1])))
            self.b.append(np.zeros((1, self.sizes[i + 1])))
        self.mW = [np.zeros_like(w) for w in self.W]
        self.vW = [np.zeros_like(w) for w in self.W]
        self.mb = [np.zeros_like(b) for b in self.b]
        self.vb = [np.zeros_like(b) for b in self.b]
        self.lr, self.l2, self.t = lr, l2, 0
        self.mu = None
        self.sd = None
        self.dropout = dropout

    # ------------------------------------------------------------------ utils
    def _norm(self, X, fit=False):
        X = np.asarray(X, dtype=np.float64)
        if fit:
            self.mu = X.mean(0, keepdims=True)
            self.sd = X.std(0, keepdims=True) + 1e-6
        return (X - self.mu) / self.sd

    def forward(self, X, train=False, rng=None):
        h = X
        acts = [h]
        for i in range(len(self.W) - 1):
            h = h @ self.W[i] + self.b[i]
            h = np.maximum(h, 0.0)
            acts.append(h)
        out = h @ self.W[-1] + self.b[-1]
        return out[:, 0], acts

    # ------------------------------------------------------------------- train
    def fit(self, X, y, epochs=300, batch=512, pos_weight=1.0, rng=None, verbose=False):
        rng = rng or np.random.default_rng(0)
        X = self._norm(X, fit=True)
        y = np.asarray(y, dtype=np.float64)
        n = len(X)
        for ep in range(epochs):
            perm = rng.permutation(n)
            for s in range(0, n, batch):
                idx = perm[s:s + batch]
                xb, yb = X[idx], y[idx]
                z, acts = self.forward(xb, train=True, rng=rng)
                p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
                w = np.where(yb > 0.5, pos_weight, 1.0)
                g = (p - yb) * w / len(idx)          # dL/dz
                gW, gb = [None] * len(self.W), [None] * len(self.b)
                delta = g[:, None]
                for i in range(len(self.W) - 1, -1, -1):
                    gW[i] = acts[i].T @ delta + self.l2 * self.W[i]
                    gb[i] = delta.sum(0, keepdims=True)
                    if i > 0:
                        delta = (delta @ self.W[i].T) * (acts[i] > 0)
                self.t += 1
                for i in range(len(self.W)):
                    self.mW[i] = 0.9 * self.mW[i] + 0.1 * gW[i]
                    self.vW[i] = 0.999 * self.vW[i] + 0.001 * gW[i] ** 2
                    mh = self.mW[i] / (1 - 0.9 ** self.t)
                    vh = self.vW[i] / (1 - 0.999 ** self.t)
                    self.W[i] -= self.lr * mh / (np.sqrt(vh) + 1e-8)
                    self.mb[i] = 0.9 * self.mb[i] + 0.1 * gb[i]
                    self.vb[i] = 0.999 * self.vb[i] + 0.001 * gb[i] ** 2
                    mh = self.mb[i] / (1 - 0.9 ** self.t)
                    vh = self.vb[i] / (1 - 0.999 ** self.t)
                    self.b[i] -= self.lr * mh / (np.sqrt(vh) + 1e-8)
            if verbose and ep % 50 == 0:
                print(f"  ep{ep} loss {self.bce(X, y):.4f}")
        return self

    def bce(self, X, y):
        z, _ = self.forward(self._norm(X))
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

    def predict_proba(self, X):
        z, _ = self.forward(self._norm(np.asarray(X, dtype=np.float64)))
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class MLPRegressor:
    """Direct regression baseline: measurement summary -> (x, y)."""

    def __init__(self, n_in, hidden=(128, 128), seed=0, lr=3e-3):
        self.rng = np.random.default_rng(seed)
        sizes = [n_in, *hidden, 2]
        self.W = [self.rng.normal(0, np.sqrt(2 / sizes[i]), (sizes[i], sizes[i + 1]))
                  for i in range(len(sizes) - 1)]
        self.b = [np.zeros((1, sizes[i + 1])) for i in range(len(sizes) - 1)]
        self.mW = [np.zeros_like(w) for w in self.W]; self.vW = [np.zeros_like(w) for w in self.W]
        self.mb = [np.zeros_like(b) for b in self.b]; self.vb = [np.zeros_like(b) for b in self.b]
        self.lr = lr; self.t = 0; self.mu = None; self.sd = None

    def _norm(self, X, fit=False):
        X = np.asarray(X, dtype=np.float64)
        if fit:
            self.mu = X.mean(0, keepdims=True); self.sd = X.std(0, keepdims=True) + 1e-6
        return (X - self.mu) / self.sd

    def fit(self, X, Y, epochs=200, batch=256):
        X = self._norm(X, fit=True); Y = np.asarray(Y, dtype=np.float64)
        n = len(X)
        for ep in range(epochs):
            perm = self.rng.permutation(n)
            for s in range(0, n, batch):
                idx = perm[s:s + batch]
                xb, yb = X[idx], Y[idx]
                h = xb; acts = [h]
                for i in range(len(self.W) - 1):
                    h = np.maximum(h @ self.W[i] + self.b[i], 0); acts.append(h)
                out = h @ self.W[-1] + self.b[-1]
                delta = 2 * (out - yb) / len(idx)
                for i in range(len(self.W) - 1, -1, -1):
                    gW = acts[i].T @ delta; gb = delta.sum(0, keepdims=True)
                    if i > 0:
                        delta = (delta @ self.W[i].T) * (acts[i] > 0)
                    self.t += 1
                    self.mW[i] = 0.9 * self.mW[i] + 0.1 * gW
                    self.vW[i] = 0.999 * self.vW[i] + 0.001 * gW ** 2
                    self.W[i] -= self.lr * (self.mW[i] / (1 - 0.9 ** self.t)) / (
                        np.sqrt(self.vW[i] / (1 - 0.999 ** self.t)) + 1e-8)
                    self.mb[i] = 0.9 * self.mb[i] + 0.1 * gb
                    self.vb[i] = 0.999 * self.vb[i] + 0.001 * gb ** 2
                    self.b[i] -= self.lr * (self.mb[i] / (1 - 0.9 ** self.t)) / (
                        np.sqrt(self.vb[i] / (1 - 0.999 ** self.t)) + 1e-8)
        return self

    def predict(self, X):
        h = self._norm(np.asarray(X, dtype=np.float64))
        for i in range(len(self.W) - 1):
            h = np.maximum(h @ self.W[i] + self.b[i], 0)
        return h @ self.W[-1] + self.b[-1]
