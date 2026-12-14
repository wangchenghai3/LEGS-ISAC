"""Dataset generation, self-supervised labels, training and inference."""

import numpy as np
from . import channel, geom
from .model import MLP, MLPRegressor


# --------------------------------------------------------------------- dataset
def build_dataset(env, n, seed, snr_ref_db=10.0, max_paths=6, max_cand=40):
    rng = np.random.default_rng(seed)
    tgts = env.sample_target(n, rng=rng, margin=1.2)
    data = []
    for t in tgts:
        rows = channel.measure(env, t, rng, snr_ref_db=snr_ref_db, max_paths=max_paths)
        if len(rows) < 6:
            continue
        arr, mask = channel.measurements_to_array(rows, len(env.anchors))
        ms = geom.MeasurementSet(arr, mask, env.anchors[:, :2])
        pts, anc, idx = geom.candidate_cloud(ms, env.walls, max_cand=max_cand)
        feats = geom.candidate_features(ms, pts, env.walls, anc)
        data.append(dict(ms=ms, pts=pts, feats=feats, anc=anc, gt=t[:2],
                         summary=summary_vector(arr, mask)))
    return data


def summary_vector(arr, mask):
    """Fingerprint-style flattened measurement signature."""
    out = []
    for m in range(arr.shape[0]):
        sub = arr[m][mask[m]]
        if len(sub) == 0:
            out.extend([0.0] * 5)
        else:
            o = np.argsort(sub[:, 0])[:1]
            best = sub[o][0]
            out.extend([best[0], best[1], best[2], best[3], len(sub) / 6.0])
    return np.asarray(out, dtype=np.float32)


# --------------------------------------------------------- self-supervised labels
def pseudo_labels(ms, pts, walls, tau=2.5, min_anchor=2):
    """Geometry-consistency pseudo labels (no ground truth).

    A hypothesis is positive when the *same* geometric point explains the
    line-of-sight delay/angle of at least `min_anchor` distinct anchors, i.e.
    multiple views agree on it.  Hypotheses that can only be explained via
    reflected (mirror) paths are negatives, because a single-bounce mirror
    always admits a ghost solution.
    """
    n_anchor = ms.anchors.shape[0]
    lab = np.zeros(len(pts), dtype=np.float32)
    for i, p in enumerate(pts):
        res, mode = geom.explain_residual(p, ms, walls)
        los_sup = (mode == 0) & (res < tau)
        n_los_anchor = len(np.unique(ms.anchor_idx[los_sup]))
        # every anchor that sees the target through a mirror path must be
        # consistent with the same hypothesis, otherwise it is a ghost
        any_sup = res < tau
        consistency = (los_sup.sum() + 0.5 * (any_sup & ~los_sup).sum()) / max(len(ms), 1)
        if n_los_anchor >= min_anchor and consistency > 0.35:
            lab[i] = 1.0
    return lab


def refined_labels(ms, pts, walls, min_anchor=3, tau=2.0, n_max=3):
    """Pseudo labels from the geometry, after path-aware refinement.

    A hypothesis is labelled positive when, after refinement, it is supported
    by at least `min_anchor` distinct anchors through short LoS residuals and
    it is among the `n_max` best-supported hypotheses of the frame.
    """
    n = len(pts)
    sup = np.zeros(n); err = np.full(n, 9.9)
    for i, q in enumerate(pts):
        r, _ = geom.refine(ms, q, walls, path_aware=True, iters=1)
        res, mode = geom.explain_residual(r, ms, walls)
        los = (mode == 0) & (res < tau)
        sup[i] = len(np.unique(ms.anchor_idx[los]))
        err[i] = float(np.mean(res[los])) if los.any() else 9.9
    lab = np.zeros(n, dtype=np.float32)
    ok = np.where(sup >= min_anchor)[0]
    if len(ok):
        order = ok[np.argsort(err[ok])][:n_max]
        lab[order] = 1.0
    return lab


def supervised_labels(pts, gt, radius=1.5):
    return (np.linalg.norm(pts - gt[None, :], axis=1) < radius).astype(np.float32)


# ------------------------------------------------------------------------ model
class HypothesisScorer:
    def __init__(self, n_feat, n_models=3, seed=0):
        self.models = [MLP(n_feat, seed=seed + i) for i in range(n_models)]

    def fit(self, Xs, ys, epochs=250):
        for i, m in enumerate(self.models):
            rng = np.random.default_rng(100 + i)
            m.fit(Xs, ys, epochs=epochs, rng=rng, pos_weight=3.0)
        return self

    def score(self, X):
        ps = np.stack([m.predict_proba(X) for m in self.models], axis=0)
        return ps.mean(0), ps.std(0)


# --------------------------------------------------------------------- pipeline
def infer(env, sample, scorer, use_ssl=True, use_huber=True, topk=1, walls=None,
          rerank=False, fuse=None, amb_thresh=2.0, path_aware=True):
    """Select the best delay-angle hypothesis and refine it geometrically.

    The learned scorer ranks the hypotheses proposed by the delay-angle cloud;
    the winner is then refined by the path-association-aware robust least
    squares, so that reflected paths act as virtual anchors whenever the
    line-of-sight set is incomplete.  `rerank`/`fuse` are ablated variants.
    """
    ms, pts, feats, anc = sample["ms"], sample["pts"], sample["feats"], sample["anc"]
    walls = walls if walls is not None else env.walls
    mean_s, std_s = scorer.score(feats)
    order = np.argsort(-mean_s)[:max(topk, 1)]
    refined = []
    for j in order:
        p, rms = geom.refine(ms, pts[j], walls, path_aware=path_aware)
        refined.append((p, rms, float(mean_s[j])))
    if rerank:
        refined = sorted(refined, key=lambda t: t[1])
    p_best, rms_best, s_best = refined[0]
    if fuse == "median" and len(refined) > 2:
        # if several distinct geometric solutions survive the refinement, the
        # estimate is ambiguous: take the coordinate-wise median of the
        # hypotheses, which is robust to the odd ghost solution.
        P = np.stack([t[0] for t in refined])
        spread = float(np.max(np.linalg.norm(P - P[0][None, :], axis=1)))
        p_hat = np.median(P, axis=0) if spread > amb_thresh else p_best
    elif fuse == "weighted" and len(refined) > 1:
        w = np.array([max(t[2], 1e-3) / (0.3 + t[1]) for t in refined])
        w = w / w.sum()
        p_hat = np.sum(np.stack([t[0] for t in refined]) * w[:, None], axis=0)
    else:
        p_hat = p_best
    sigma = 0.55 + 1.35 * float(std_s[order[0]]) + 0.55 * rms_best
    return p_hat, float(sigma)


def infer_ls(env, sample):
    return geom.ls_toa(sample["ms"], env.anchors[:, :2])


def infer_ransac(env, sample, seed=0):
    return geom.ransac_multilateration(sample["ms"], env.anchors[:, :2], seed=seed)


def infer_knn(train, sample, k=10):
    X = np.stack([s["summary"] for s in train])
    Y = np.stack([s["gt"] for s in train])
    q = sample["summary"]
    d = np.linalg.norm(X - q[None, :], axis=1)
    idx = np.argsort(d)[:k]
    w = 1.0 / (d[idx] + 1e-3)
    return (Y[idx] * w[:, None]).sum(0) / w.sum()


# ---------------------------------------------------------------------- metrics
def summarize(errs, sigmas=None):
    e = np.asarray(errs, dtype=float)
    e = e[np.isfinite(e)]
    out = {
        "rmse": float(np.sqrt(np.mean(e ** 2))),
        "mae": float(np.mean(e)),
        "median": float(np.median(e)),
        "p90": float(np.percentile(e, 90)),
        "acc1m": float(np.mean(e < 1.0)),
        "n": int(len(e)),
    }
    if sigmas is not None:
        s = np.asarray(sigmas, dtype=float)[np.isfinite(e)]
        # 2-D isotropic Gaussian: r / sigma ~ Rayleigh, P(r <= z*sigma) = 1-exp(-z^2/2)
        z = e / np.maximum(s, 1e-6)
        out["cov68"] = float(np.mean(1 - np.exp(-z ** 2 / 2)) if False else np.mean(z <= 1.515))
        out["cov90"] = float(np.mean(z <= 2.146))
        out["ece"] = float(abs(out["cov90"] - 0.90))
    return out

