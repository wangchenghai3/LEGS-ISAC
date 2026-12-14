"""Geometry engine: candidate hypotheses, consistency features and robust refinement."""

import numpy as np
from scipy.optimize import least_squares

C_LIGHT = 299_792_458.0
SIG_R = 0.18          # nominal range noise (m) used for normalising residuals
SIG_A = np.deg2rad(1.5)


def ang_diff(a, b):
    d = a - b
    return np.arctan2(np.sin(d), np.cos(d))


class MeasurementSet:
    """Dense view of the ISAC measurement list for one target."""

    def __init__(self, arr, mask, anchors):
        self.arr = arr                      # (M, K, 5)
        self.mask = mask                    # (M, K)
        self.anchors = np.asarray(anchors)[:, :2]
        idx = np.argwhere(mask)
        self.anchor_idx = idx[:, 0]
        self.path_idx = idx[:, 1]
        self.r = arr[idx[:, 0], idx[:, 1], 0].astype(float)
        self.az = np.arctan2(arr[idx[:, 0], idx[:, 1], 2],
                            arr[idx[:, 0], idx[:, 1], 1]).astype(float)
        self.pw = arr[idx[:, 0], idx[:, 1], 3].astype(float)
        self.snr = arr[idx[:, 0], idx[:, 1], 4].astype(float)
        self.a = self.anchors[self.anchor_idx]
        # per-path range / angle std from the estimator CRB
        snr_lin = 10 ** (self.snr / 10)
        self.sr = C_LIGHT / (2 * 4e8 * np.sqrt(2 * np.maximum(snr_lin, 1e-3))) * 3.0
        self.sa = np.deg2rad(60.0) / np.sqrt(np.maximum(snr_lin, 1e-3) * 64.0)
        self.sr = np.clip(self.sr, 0.02, 1.5)
        self.sa = np.clip(self.sa, np.deg2rad(0.2), np.deg2rad(8.0))

    def __len__(self):
        return len(self.r)


def mirror_point(p, wall):
    n, off = wall
    dst = p @ n - off
    return p - 2 * dst[..., None] * n


def candidate_cloud(ms, walls, max_cand=40):
    """Single-anchor delay-angle hypotheses: p = a + r * u(az)."""
    pts = ms.a + ms.r[:, None] * np.stack([np.cos(ms.az), np.sin(ms.az)], axis=1)
    if len(pts) > max_cand:
        order = np.argsort(-ms.pw)[:max_cand]
        idx = order
    else:
        idx = np.arange(len(pts))
    return pts[idx], ms.anchor_idx[idx], idx


def explain_residual(p, ms, walls):
    """Best normalised residual of every path under a LoS or 1-bounce hypothesis.

    Returns (res (N,), mode (N,)) where mode 0 = LoS, 1..4 = reflection wall.
    """
    N = len(ms)
    vec = p[None, :] - ms.a                           # (N,2)
    dist = np.linalg.norm(vec, axis=1)
    az = np.arctan2(vec[:, 1], vec[:, 0])
    r_los = np.abs(dist - ms.r) / ms.sr
    a_los = np.abs(ang_diff(az, ms.az)) / ms.sa
    res = np.hypot(r_los, a_los)
    mode = np.zeros(N, dtype=int)
    for wi, wall in enumerate(walls):
        pm = mirror_point(p, wall)
        v = pm[None, :] - ms.a
        d = np.linalg.norm(v, axis=1)
        aa = np.arctan2(v[:, 1], v[:, 0])
        rr = np.abs(d - ms.r) / ms.sr
        ar = np.abs(ang_diff(aa, ms.az)) / ms.sa
        cur = np.hypot(rr, ar)
        better = cur < res
        res = np.where(better, cur, res)
        mode = np.where(better, wi + 1, mode)
    return res, mode


def candidate_features(ms, pts, walls, anchor_of, tau=3.0):
    """Feature matrix for a candidate cloud (N, F)."""
    feats = []
    n_anchor = ms.anchors.shape[0]
    for i, p in enumerate(pts):
        res, mode = explain_residual(p, ms, walls)
        support = res < tau
        n_sup = int(support.sum())
        n_sup_anchor = len(np.unique(ms.anchor_idx[support]))
        # residual statistics of supported paths
        rs = res[support]
        f = [
            n_sup / max(len(ms), 1),
            n_sup_anchor / n_anchor,
            float(np.mean(rs)) if n_sup else 10.0,
            float(np.min(res)),
            float(np.sort(res)[:3].mean()),
            ms.r[int(np.argmin(res))] / 50.0,
            ms.snr[int(np.argmin(res))] / 20.0,
            ms.pw[int(np.argmin(res))] / 10.0,
            float(np.mean(mode[support] > 0)) if n_sup else 0.0,
            float(np.std(res)),
            float(np.sum(support & (mode == 0))) / max(len(ms), 1),
            float(anchor_of[i]) / n_anchor,
            len(np.unique(ms.anchor_idx[(mode == 0) & support])) / n_anchor,
            float(np.sum(mode == 0) / max(len(ms), 1)),
        ]
        feats.append(f)
    F = np.asarray(feats, dtype=np.float32)
    return np.nan_to_num(F, nan=0.0, posinf=10.0, neginf=-10.0)


def refine(ms, p0, walls, weights=None, safe=True, path_aware=True, iters=2):
    """Path-association-aware robust refinement.

    Every delay-angle measurement is explained either by a line-of-sight or by
    a single-bounce hypothesis; the latter is turned into an augmented anchor
    located at the mirror image of the anchor w.r.t. the reflecting wall.  The
    refinement therefore marginalises over the path association chosen for the
    current hypothesis, and stays solvable when too few LoS paths survive.
    """
    p0 = np.asarray(p0, dtype=float)
    if weights is None:
        weights = np.ones(len(ms))
    p = p0.copy()
    rms = 1e3
    for _ in range(max(1, iters)):
        res, mode = explain_residual(p, ms, walls)
        los = (mode == 0) & (res < 4.0)
        if len(np.unique(ms.anchor_idx[los])) >= 3:
            sel, use_mode = los, np.zeros(len(mode), dtype=int)
        elif path_aware:
            sel = res < 3.0
            use_mode = mode
            if len(np.unique(ms.anchor_idx[sel])) < 3:
                sel, use_mode = res < 6.0, mode
            if sel.sum() < 3:
                sel, use_mode = los, np.zeros(len(mode), dtype=int)
        else:
            sel = res < 8.0
            use_mode = np.zeros(len(mode), dtype=int)
        if sel.sum() < 2:
            return p0, 1e3
        a = ms.a[sel].copy()
        for wi, wall in enumerate(walls):
            m = (use_mode[sel] == wi + 1)
            if m.any():
                a[m] = mirror_point(a[m], wall)
        r = ms.r[sel]
        w = weights[sel] / (ms.sr[sel] ** 2)
        w = w / w.max()

        def fun(q, a=a, r=r, w=w):
            d = np.linalg.norm(q[None, :] - a, axis=1)
            return np.sqrt(w) * (d - r)

        try:
            sol = least_squares(fun, p, loss="huber", f_scale=0.25,
                                xtol=1e-10, ftol=1e-10, max_nfev=200)
            cand = sol.x
            if safe and not np.all(np.isfinite(cand)):
                return p0, 1e3
            p = cand
            rms = float(np.sqrt(np.mean(fun(p) ** 2)))
        except Exception:
            return p0, 1e3
    return p, rms


WALLS_CACHE = {"w": []}


# ------------------------------------------------------------------ baselines
def ls_toa(ms, anchors):
    """Robust multilateration with the first detected path of every anchor.

    This is the standard ISAC baseline: it assumes the earliest path is always
    the line-of-sight one.  A Huber loss limits the damage of blocked anchors.
    """
    a_list, r_list, w_list = [], [], []
    for m in range(len(anchors)):
        idx = np.where(ms.anchor_idx == m)[0]
        if len(idx) == 0:
            continue
        k = idx[np.argmin(ms.r[idx])]
        a_list.append(anchors[m]); r_list.append(ms.r[k])
        w_list.append(1.0 / max(ms.sr[k] ** 2, 1e-6))
    if len(a_list) < 3:
        return np.array([np.nan, np.nan])
    A = np.asarray(a_list); r = np.asarray(r_list); w = np.asarray(w_list)
    w = w / w.sum()

    def fun(p):
        return np.sqrt(w) * (np.linalg.norm(p[None, :] - A, axis=1) - r)

    starts = [A.mean(0)]
    try:
        ref = A[0]
        M = 2 * (A[1:] - ref)
        b = (r[0] ** 2 - r[1:] ** 2) + (np.sum(A[1:] ** 2, 1) - np.sum(ref ** 2))
        x, *_ = np.linalg.lstsq(M, b, rcond=None)
        if np.all(np.isfinite(x)):
            starts.insert(0, x)
    except Exception:
        pass
    best, best_c = None, np.inf
    for x0 in starts:
        try:
            sol = least_squares(fun, x0, loss="huber", f_scale=0.5, max_nfev=200)
            c = float(np.sum(np.minimum(fun(sol.x) ** 2, 4.0)))
            if c < best_c and np.all(np.isfinite(sol.x)):
                best_c, best = c, sol.x
        except Exception:
            continue
    return best if best is not None else np.array([np.nan, np.nan])


def ransac_multilateration(ms, anchors, n_iter=80, thresh=2.5, seed=0):
    """RANSAC + weighted least squares on the first path of each anchor."""
    rng = np.random.default_rng(seed)
    M = len(anchors)
    pts = np.full((M, 2), np.nan); rr = np.full(M, np.nan); ww = np.zeros(M)
    for m in range(M):
        idx = np.where(ms.anchor_idx == m)[0]
        if len(idx):
            k = idx[np.argmin(ms.r[idx])]
            pts[m] = anchors[m]; rr[m] = ms.r[k]; ww[m] = 1.0 / max(ms.sr[k] ** 2, 1e-6)
    ok = ~np.isnan(rr)
    if ok.sum() < 3:
        return np.array([np.nan, np.nan])
    pts, rr, ww = pts[ok], rr[ok], ww[ok]
    n = len(rr)

    def wls(P, R, W, x0):
        W = W / W.max()

        def fun(x):
            return np.sqrt(W) * (np.linalg.norm(x[None, :] - P, axis=1) - R)

        try:
            sol = least_squares(fun, x0, loss="huber", f_scale=0.6, max_nfev=150)
            return sol.x if np.all(np.isfinite(sol.x)) else None
        except Exception:
            return None

    best, best_in, best_x = None, 0, None
    for _ in range(n_iter):
        sel = rng.choice(n, size=min(3, n), replace=False)
        A, r = pts[sel], rr[sel]
        ref = A[0]
        Mm = 2 * (A[1:] - ref)
        b = (r[0] ** 2 - r[1:] ** 2) + (np.sum(A[1:] ** 2, 1) - np.sum(ref ** 2))
        try:
            x, *_ = np.linalg.lstsq(Mm, b, rcond=None)
        except Exception:
            continue
        if not np.all(np.isfinite(x)):
            continue
        d = np.abs(np.linalg.norm(pts - x, axis=1) - rr)
        inl = d < thresh
        if inl.sum() > best_in:
            best_in, best, best_x = int(inl.sum()), inl, x
    if best_x is None:
        best_x = pts.mean(0); best = np.ones(n, dtype=bool)
    x = wls(pts[best], rr[best], ww[best], best_x)
    if x is None:
        x = wls(pts, rr, ww, best_x)
    return x if x is not None else pts.mean(0)


