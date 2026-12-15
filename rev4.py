"""Revision experiments v4 -- LEGS-ISAC (fixes for review round 3).

Addresses review items:
  (R3-1) Add an information-symmetric max-support baseline: plain (non-attributed)
         hypothesis selection + the SAME attributed refinement used by Ours, so the
         only difference from Ours is the initialisation.  The previously reported
         "MaxSupport-Geo" (mode-aware scoring + 2-sweep path-aware refine) is kept
         and relabelled as a separate implementation.
  (R3-2) Scale calibration: minimise the TRUE negative log-likelihood (the v3 code
         passed the per-sample NLL contributions to least_squares, minimising the
         sum of squares instead of the sum), and fit on ten labelled training
         targets per seed, evaluating on the disjoint test split.
  (R3-4) Two-level (seed-level cluster) bootstrap for the paired comparison.
  (R3-6) Sample counts are reported exactly as obtained (per-seed n varies).

Usage: python rev4.py base[:nseed] calib[:nseed] auc
"""
import os, sys, json, time
import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import rev3 as R  # reuse refine / ours / pick_maxsupport_plain / eval_fn / mets

RES4 = os.path.join(HERE, "results_v4")
os.makedirs(RES4, exist_ok=True)


def save(name, obj):
    with open(os.path.join(RES4, name), "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    print("saved", name, flush=True)


# ------------------------------------------------------------- new baseline
def bl_maxsupport_attrib(env, s, tau=3.0):
    """Plain max-support initialisation + attributed 4-sweep refinement.

    Identical to Ours except that the initial point comes from the plain
    (non-mirrored) max-support rule instead of the anchor centroid.
    """
    j = R.pick_maxsupport_plain(env, s, tau=tau)
    return R.ours(env, s, mode_aware=True, p0=s["pts"][j])[0]


# ------------------------------------------------------------- NLL fit
def fit_nll(rho, err, k_min=0.0):
    """Maximum-likelihood fit of sigma = c + k * rho, minimising sum NLL."""
    rho = np.asarray(rho, float)
    err = np.asarray(err, float)
    hi = np.percentile(rho, 99) + 1e-9
    r = np.clip(rho, 0.0, hi)

    def nll(th):
        c, k = abs(th[0]), max(th[1], 0.0)
        s = np.maximum(c + k * r, 1e-3)
        return float(np.sum(np.log(s) + err ** 2 / (2.0 * s ** 2)))

    best = None
    for init in ([0.25, 0.0], [0.5, 0.0], [1.0, 0.0], [2.0, 0.1], [0.1, 0.5]):
        res = minimize(nll, np.asarray(init, float), method="Nelder-Mead",
                       options=dict(maxiter=8000, xatol=1e-7, fatol=1e-9))
        if best is None or res.fun < best.fun:
            best = res
    c, k = float(abs(best.x[0])), float(max(best.x[1], 0.0))
    return max(c, 1e-3), k, r, hi


# ------------------------------------------------------------- two-level bootstrap
def cluster_boot(a_list, b_list, nb=4000, seed=0):
    """Paired cluster bootstrap: resample seeds, then all samples inside them."""
    rng = np.random.default_rng(seed)
    S = len(a_list)
    d = np.empty(nb)
    for t in range(nb):
        idx = rng.integers(0, S, S)
        A = np.concatenate([a_list[i] for i in idx])
        B = np.concatenate([b_list[i] for i in idx])
        d[t] = float(np.sqrt(np.mean(A ** 2)) - np.sqrt(np.mean(B ** 2)))
    p = 2.0 * min(float((d <= 0).mean()), float((d >= 0).mean()))
    return dict(rmse_a=float(np.sqrt(np.mean(np.concatenate(a_list) ** 2))),
                rmse_b=float(np.sqrt(np.mean(np.concatenate(b_list) ** 2))),
                delta=float(np.sqrt(np.mean(np.concatenate(a_list) ** 2)) -
                            np.sqrt(np.mean(np.concatenate(b_list) ** 2))),
                ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                p=float(max(p, 1.0 / nb)), n_seed=S, nb=nb)


# ------------------------------------------------------------- stage: main table
METHODS = ["Ours", "MaxSupport-Geo*", "MaxSupport-Geo-dagger",
           "MaxSupport-Geo", "AllPath-WLS"]


def stage_base(n_seed=10):
    per = {k: [] for k in METHODS}
    pooled = {k: [] for k in METHODS}
    rho_all, err_ours = [], []
    for sd in range(n_seed):
        t0 = time.time()
        env, tr, te = R.env_by(s=sd)
        e = {}
        e["Ours"], rho = R.eval_ours(env, te)
        e["MaxSupport-Geo*"] = R.eval_fn(te, lambda s: R.bl_maxsupport_nomode(env, s))
        e["MaxSupport-Geo-dagger"] = R.eval_fn(te, lambda s: bl_maxsupport_attrib(env, s))
        e["MaxSupport-Geo"] = R.eval_fn(te, lambda s: R.bl_geo_maxsupport(env, s))
        e["AllPath-WLS"] = R.eval_fn(te, lambda s: R.bl_allpath_wls(env, s))
        rho_all.append(rho)
        err_ours.append(e["Ours"])
        for k in METHODS:
            per[k].append(R.mets(e[k]))
            pooled[k].append(e[k])
        print("seed %d %.0fs " % (sd, time.time() - t0) +
              " ".join("%s=%.2f" % (k, per[k][-1]["rmse"]) for k in METHODS), flush=True)
    out = {"n_seed": n_seed,
           "n_per_seed": [int(len(x)) for x in pooled["Ours"]],
           "per_method": {k: per[k] for k in METHODS},
           "pooled": {k: R.mets(np.concatenate(pooled[k])) for k in METHODS},
           "paired_vs_ours": {k: cluster_boot(pooled["Ours"], pooled[k])
                              for k in METHODS if k != "Ours"}}
    save("base_v4.json", out)
    np.save(os.path.join(RES4, "rho.npy"), np.concatenate(rho_all))
    np.save(os.path.join(RES4, "err.npy"), np.concatenate(err_ours))


# ------------------------------------------------------------- stage: calibration
def stage_calib(bp=0.25, n_seed=10, tag="main", n_fit=10):
    rows = []
    sig_all, err_all, rho_all = [], [], []
    for sd in range(n_seed):
        t0 = time.time()
        env, tr, te = R.env_by(bp=bp, s=sd)
        e_f, r_f = [], []
        for s in tr[:n_fit]:
            p, rms, _ = R.ours(env, s)
            e_f.append(float(np.linalg.norm(p - s["gt"])))
            r_f.append(float(rms))
        c, k, rc, hi = fit_nll(r_f, e_f, 0.0)
        e, rho = R.eval_ours(env, te)
        rq = np.clip(rho, 0.0, hi)
        sig = np.maximum(c + k * rq, 1e-3)
        cov = R.coverage(sig, e)
        rows.append(dict(seed=sd, c=c, k=k, rmse=float(np.sqrt(np.mean(e ** 2))),
                         mean_sigma=float(np.mean(sig)), n=int(len(e)), cov=cov,
                         sigma_fit_targets=[float(x) for x in
                                            (c + k * np.clip(np.array(r_f), 0, hi))]))
        sig_all.append(sig)
        err_all.append(e)
        rho_all.append(rho)
        print("calib seed %d %.0fs c=%.3f k=%.4f cov68=%.3f cov90=%.3f rmse=%.2f" %
              (sd, time.time() - t0, c, k, cov["cov68"], cov["cov90"],
               rows[-1]["rmse"]), flush=True)

    sig = np.concatenate(sig_all)
    err = np.concatenate(err_all)
    rho = np.concatenate(rho_all)
    cov_cal = R.coverage(sig, err)
    cov_raw = R.coverage(np.maximum(rho, 1e-3), err)
    cov_const = R.coverage(np.full_like(err, float(np.mean(err))), err)
    rho_s = spearmanr(rho, err)
    out = {"bp": bp, "n_seed": n_seed, "n_fit": n_fit,
           "protocol": "sigma=c+k*rho fitted on ten labelled training targets per seed "
                       "(NLL), evaluated on the disjoint test split",
           "per_seed": rows,
           "c_mean": float(np.mean([r["c"] for r in rows])),
           "k_mean": float(np.mean([r["k"] for r in rows])),
           "k_bounded_zero": bool(all(r["k"] < 1e-6 for r in rows)),
           "mean_sigma": float(np.mean(sig)),
           "spearman_rho_err": float(rho_s.statistic), "spearman_p": float(rho_s.pvalue),
           "uncalibrated": cov_raw, "const_baseline": cov_const, "calibrated": cov_cal,
           "rmse": float(np.sqrt(np.mean(err ** 2))), "n": int(len(err)),
           "err_p50": float(np.percentile(err, 50)), "err_p90": float(np.percentile(err, 90)),
           "rho_p50": float(np.percentile(rho, 50)), "rho_p90": float(np.percentile(rho, 90))}
    save("calib_v4_%s.json" % tag, out)
    return out


# ------------------------------------------------------------- stage: AUC (held-out)
def stage_auc():
    from sklearn.metrics import roc_auc_score
    from legs_isac import pipeline as P
    out = {}
    env0, tr0, te0 = R.env_by(s=0)
    Xs, ys = [], []
    for s in tr0:
        Xs.append(s["feats"])
        ys.append(P.pseudo_labels(s["ms"], s["pts"], env0.walls))
    X = np.concatenate(Xs)
    y = np.concatenate(ys)
    sc = P.HypothesisScorer(X.shape[1], n_models=3, seed=3)
    for i, m in enumerate(sc.models):
        m.fit(X, y, epochs=350, rng=np.random.default_rng(11 + i), pos_weight=5.0)
    out["train_pos_rate"] = float(y.mean())

    def auc_on(split, tag):
        z, lab = [], []
        for s in split:
            m, _ = sc.score(s["feats"])
            m = (m - m.min()) / (float(m.max() - m.min()) + 1e-9)
            for i, p in enumerate(s["pts"]):
                z.append(m[i])
                lab.append(1.0 if np.linalg.norm(p - s["gt"]) < 1.0 else 0.0)
        z = np.asarray(z)
        lab = np.asarray(lab)
        out[tag] = dict(auc=float(roc_auc_score(lab, z)), pos_rate=float(lab.mean()),
                        n=int(len(lab)))

    auc_on(te0[:80], "heldout_seed0")
    env1, tr1, te1 = R.env_by(s=1)
    auc_on(te1[:80], "heldout_seed1")
    auc_on(tr0[:40], "train_sample")
    save("auc_v4.json", out)


# stage: legacy (non-geometric) baselines re-run per seed so that their paired
# comparison against Ours uses the same two-level bootstrap as the geometric ones
LEGACY = ["LS-ToA", "RANSAC-ML", "KNN-fp", "MLP-fp"]


def stage_ext(n_seed=10):
    from legs_isac.model import MLPRegressor
    per = {k: [] for k in LEGACY}
    pooled = {k: [] for k in LEGACY}
    ours = []
    for sd in range(n_seed):
        t0 = time.time()
        env, tr, te = R.env_by(s=sd)
        e = {}
        e["LS-ToA"] = R.eval_fn(te, lambda s: R.geom.ls_toa(s["ms"], s["ms"].anchors))
        e["RANSAC-ML"] = R.eval_fn(te, lambda s: R.geom.ransac_multilateration(
            s["ms"], env.anchors[:, :2], seed=1))
        e["KNN-fp"] = R.eval_fn(te, lambda s: R.pipeline.infer_knn(tr, s, k=10))
        Xtr = np.stack([s["summary"] for s in tr])
        Ytr = np.stack([s["gt"] for s in tr])
        reg = MLPRegressor(Xtr.shape[1], seed=0).fit(Xtr, Ytr, epochs=200)
        e["MLP-fp"] = R.eval_fn(te, lambda s: reg.predict(s["summary"][None, :])[0])
        e["Ours"] = R.eval_ours(env, te)[0]
        for k in LEGACY:
            per[k].append(R.mets(e[k]))
            pooled[k].append(e[k])
        ours.append(e["Ours"])
        print("ext seed %d %.0fs " % (sd, time.time() - t0) +
              " ".join("%s=%.2f/%.3f" % (k, per[k][-1]["rmse"], per[k][-1]["acc1m"])
                       for k in LEGACY), flush=True)
    out = {"n_seed": n_seed,
           "n_per_seed": [int(len(x)) for x in ours],
           "per_method": {k: per[k] for k in LEGACY},
           "pooled": {k: R.mets(np.concatenate(pooled[k])) for k in LEGACY},
           "ours_pooled": R.mets(np.concatenate(ours)),
           "paired_vs_ours": {k: cluster_boot(ours, pooled[k]) for k in LEGACY}}
    save("base_v4_ext.json", out)
    return out


def _n(tok, dflt):
    return int(tok.split(":")[1]) if ":" in tok else dflt


if __name__ == "__main__":
    stages = sys.argv[1:] or ["base"]
    for st in stages:
        print("== stage", st, flush=True)
        if st.startswith("base"):
            stage_base(_n(st, 10))
        elif st.startswith("calib"):
            stage_calib(bp=0.25, n_seed=_n(st, 10), tag="main")
        elif st.startswith("bp"):
            for bp in [0.05, 0.45]:
                stage_calib(bp=bp, n_seed=_n(st, 10), tag="bp%d" % int(bp * 100))
        elif st.startswith("auc"):
            stage_auc()
        elif st.startswith("ext"):
            stage_ext(_n(st, 10))
    print("done", flush=True)
