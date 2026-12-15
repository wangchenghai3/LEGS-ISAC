"""Revision experiments v3 -- LEGS-ISAC (targeted fixes for review round 2).

Addresses:
  (M2) information-symmetric baselines: a genuinely attribution-free full-path
       baseline (AllPath-WLS) and a max-support baseline refined WITHOUT mode
       attribution, giving a clean 2x2 (initialisation x attribution) decomposition.
  (M3) AUC computed on held-out data instead of training samples.
  (M5) scale calibration refitted with k >= 0 bound; sample-level discriminability
       reported via Spearman(rho, err); global-scale claim checked.

Usage: python rev3.py [base] [calib_bp] [auc]
"""
import os, sys, json, time
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import spearmanr

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
from legs_isac import channel, geom, pipeline

RES3 = os.path.join(CODE, "results_v3")
os.makedirs(RES3, exist_ok=True)
CACHE = {}


def save(name, obj):
    with open(os.path.join(RES3, name), "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    print("saved", name, flush=True)


def env_by(name="office", snr=10.0, bp=0.25, s=0):
    key = (name, snr, bp, s)
    if key not in CACHE:
        env = channel.ENVS[name](block_prob=bp)
        tr = pipeline.build_dataset(env, 500, seed=11 + 1000 * s, snr_ref_db=snr)
        te = pipeline.build_dataset(env, 220, seed=77 + 1000 * s, snr_ref_db=snr)
        CACHE[key] = (env, tr, te)
    return CACHE[key]


# ----------------------------------------------------------------- solver
def refine(ms, sel, p0, walls, iters=4, mode_aware=True, loss="huber", f_scale=0.25):
    sel = np.asarray(sel, bool)
    p = np.asarray(p0, float).copy()
    if sel.sum() < 3:
        return p, 1e3, 0
    rms = 1e3
    a0 = ms.a[sel]
    r0 = ms.r[sel]
    w0 = 1.0 / np.maximum(ms.sr[sel] ** 2, 1e-6)
    w0 = w0 / w0.max()
    for _ in range(iters):
        if mode_aware:
            _, mode = geom.explain_residual(p, ms, walls)
            a = a0.copy()
            for wi, wall in enumerate(walls):
                m = (mode[sel] == wi + 1)
                if m.any():
                    a[m] = geom.mirror_point(a[m], wall)
        else:
            a = a0

        def fun(q, a=a):
            return np.sqrt(w0) * (np.linalg.norm(q[None, :] - a, axis=1) - r0)

        try:
            sol = least_squares(fun, p, loss=loss, f_scale=f_scale, max_nfev=200)
        except Exception:
            return np.asarray(p0, float), 1e3, 0
        if not np.all(np.isfinite(sol.x)):
            return np.asarray(p0, float), 1e3, 0
        p = sol.x
        rms = float(np.sqrt(np.mean(fun(p) ** 2)))
    res, _ = geom.explain_residual(p, ms, walls)
    nsup = int(sum(1 for ai in np.unique(ms.anchor_idx[sel])
                   if np.any((ms.anchor_idx[sel] == ai) & (res[sel] < 3.0))))
    return p, rms, nsup


def ours(env, s, mode_aware=True, p0=None):
    ms = s["ms"]
    keep = np.ones(len(ms), bool)
    if p0 is None:
        p0 = np.asarray(ms.anchors, float).mean(0)
    return refine(ms, keep, p0, env.walls, iters=4, mode_aware=mode_aware)


def pick_maxsupport_plain(env, s, tau=3.0):
    """Hypothesis selection with PLAIN (non-mirrored) residuals -- no attribution."""
    ms = s["ms"]
    best = None
    for j, p in enumerate(s["pts"]):
        d = np.linalg.norm(p[None, :] - ms.a, axis=1)
        res = np.abs(d - ms.r)
        ns = 0
        for ai in range(ms.anchors.shape[0]):
            m = ms.anchor_idx == ai
            if m.any() and res[m].min() < tau:
                ns += 1
        key = (ns, -float(np.mean(np.sort(res)[:3])))
        if best is None or key > best[0]:
            best = (key, j)
    return best[1]



def bl_geo_maxsupport(env, s, tau=3.0):
    """Original MaxSupport-Geo baseline (as in rev2.py): mode-aware scoring +
    mode-attributed refinement."""
    ms = s["ms"]
    st = []
    for p in s["pts"]:
        res, _ = geom.explain_residual(p, ms, env.walls)
        ns = 0
        for ai in range(ms.anchors.shape[0]):
            m = ms.anchor_idx == ai
            if m.any() and res[m].min() < tau:
                ns += 1
        st.append((ns, -float(np.mean(np.sort(res)[:3]))))
    j = int(max(range(len(st)), key=lambda i: st[i]))
    p, _ = geom.refine(ms, s["pts"][j], env.walls, path_aware=True)
    return p

def bl_allpath_wls(env, s):
    return ours(env, s, mode_aware=False)[0]


def bl_maxsupport_nomode(env, s):
    j = pick_maxsupport_plain(env, s)
    return ours(env, s, mode_aware=False, p0=s["pts"][j])[0]


# ----------------------------------------------------------------- metrics
def eval_fn(te, fn):
    e = []
    for s in te:
        p = np.asarray(fn(s), float)
        e.append(float(np.linalg.norm(p - s["gt"])) if np.all(np.isfinite(p)) else 50.0)
    return np.array(e)


def eval_ours(env, te, **kw):
    e, rho = [], []
    for s in te:
        p, rms, _ = ours(env, s, **kw)
        e.append(float(np.linalg.norm(p - s["gt"])))
        rho.append(float(rms))
    return np.array(e), np.array(rho)


def mets(e):
    e = np.asarray(e, float)
    return dict(rmse=float(np.sqrt(np.mean(e ** 2))), mae=float(np.mean(e)),
                median=float(np.median(e)), p90=float(np.percentile(e, 90)),
                acc1m=float(np.mean(e <= 1.0)), n=int(len(e)))


def pair_boot(a, b, nb=4000, seed=0):
    a = np.asarray(a, float); b = np.asarray(b, float)
    rng = np.random.default_rng(seed); n = len(a)
    idx = rng.integers(0, n, (nb, n))
    d = np.sqrt((a[idx] ** 2).mean(1)) - np.sqrt((b[idx] ** 2).mean(1))
    p = 2 * min(float((d <= 0).mean()), float((d >= 0).mean()))
    return dict(rmse_a=float(np.sqrt(np.mean(a ** 2))), rmse_b=float(np.sqrt(np.mean(b ** 2))),
                delta=float(np.sqrt(np.mean(a ** 2)) - np.sqrt(np.mean(b ** 2))),
                ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                p=float(max(p, 1.0 / nb)))


# ----------------------------------------------------------------- stages
NEW = ["AllPath-WLS", "MaxSupport-Geo*"]
REF = ["Ours", "MaxSupport-Geo"]


def stage_base(n_seed=10):
    per = {k: [] for k in NEW + REF}
    pooled = {k: [] for k in NEW + REF}
    rho_all, err_ours, block_all = [], [], []
    for sd in range(n_seed):
        t0 = time.time()
        env, tr, te = env_by(s=sd)
        e = {}
        e["AllPath-WLS"] = eval_fn(te, lambda s: bl_allpath_wls(env, s))
        e["MaxSupport-Geo*"] = eval_fn(te, lambda s: bl_maxsupport_nomode(env, s))
        e["MaxSupport-Geo"] = eval_fn(te, lambda s: bl_geo_maxsupport(env, s))
        e["Ours"], rho = eval_ours(env, te)
        rho_all.append(rho); err_ours.append(e["Ours"])
        block_all.append(np.array([s.get("pb", 0.25) for s in te], float))
        for k in e:
            per[k].append(mets(e[k])); pooled[k].append(e[k])
        print("seed %d %.0fs " % (sd, time.time() - t0) +
              " ".join("%s=%.2f" % (k, per[k][-1]["rmse"]) for k in e), flush=True)
    pooled = {k: np.concatenate(v) for k, v in pooled.items()}
    out = {"n_seed": n_seed,
           "per_method": {k: per[k] for k in pooled},
           "pooled": {k: mets(pooled[k]) for k in pooled},
           "paired_vs_ours": {k: pair_boot(pooled["Ours"], pooled[k]) for k in pooled if k != "Ours"}}
    save("base_v3.json", out)
    np.save(os.path.join(RES3, "rho.npy"), np.concatenate(rho_all))
    np.save(os.path.join(RES3, "err.npy"), np.concatenate(err_ours))


def coverage(sigma, err):
    z = err / np.maximum(sigma, 1e-6)
    out = {}
    for nom in [0.50, 0.68, 0.90]:
        from math import sqrt
        from scipy.special import ndtri
        k = float(ndtri(0.5 + nom / 2.0))
        out["cov%d" % int(nom * 100)] = float(np.mean(np.abs(z) <= k))
    zs = np.linspace(0.05, 2.5, 25)
    nom = np.array([2 * 0.5 * (1 + np.math.erf(q / np.sqrt(2))) - 1 if hasattr(np, "math") else 0 for q in zs])
    from scipy.special import erf as serf
    nom = np.array([float(serf(q / np.sqrt(2.0))) for q in zs])
    emp = np.array([float(np.mean(np.abs(z) <= q)) for q in zs])
    out["ece"] = float(np.mean(np.abs(emp - nom)))
    out["curve_z"] = [float(x) for x in zs]
    out["curve_nominal"] = [float(x) for x in nom]
    out["curve_empirical"] = [float(x) for x in emp]
    return out


def fit_scale(rho, err, k_min=0.0):
    rho = np.asarray(rho, float); err = np.asarray(err, float)
    hi = np.percentile(rho, 99) + 1e-9
    r = np.clip(rho, 0, hi)
    best = None
    for init in ([0.25, 0.0], [0.2, 0.2], [0.1, 0.5], [0.3, 1.0]):
        def resid(th):
            c, k = th
            s = np.maximum(c + k * r, 1e-3)
            return np.log(s) + (err ** 2) / (2 * s ** 2)
        try:
            sol = least_squares(resid, init, bounds=([1e-3, k_min], [5.0, 10.0]), max_nfev=4000)
        except Exception:
            continue
        if best is None or sol.cost < best.cost:
            best = sol
    c, k = float(best.x[0]), float(best.x[1])
    return c, k, r, hi


def stage_calib(bp=0.25, n_seed=10, tag="main"):
    out = {"bp": bp, "n_seed": n_seed}
    R, E = [], []
    for sd in range(n_seed):
        env, tr, te = env_by(bp=bp, s=sd)
        e, rho = eval_ours(env, te)
        R.append(rho); E.append(e)
        print("calib seed %d rmse=%.2f" % (sd, float(np.sqrt(np.mean(e ** 2)))), flush=True)
    rho = np.concatenate(R); err = np.concatenate(E)
    c, k, rc, hi = fit_scale(rho, err, 0.0)
    sig_cal = np.maximum(c + k * rc, 1e-3)
    sig_const = np.full_like(err, float(np.mean(err) * 1.0))
    # uncalibrated: constant scale = mean |err| (as in v2 report baseline)
    sig_unc = np.full_like(err, float(np.mean(c + 0.0 * rc)))
    rho_s = float(spearmanr(rho, err).statistic)
    out.update({
        "k": k, "c": c, "k_bounded_zero": bool(k < 1e-6),
        "spearman_rho_err": rho_s,
        "spearman_p": float(spearmanr(rho, err).pvalue),
        "mean_sigma": float(np.mean(sig_cal)),
        "sigma_const_fit": float(c),
        "rho_p50": float(np.percentile(rho, 50)), "rho_p90": float(np.percentile(rho, 90)),
        "err_p50": float(np.percentile(err, 50)), "err_p90": float(np.percentile(err, 90)),
        "uncalibrated": coverage(sig_unc, err),
        "calibrated": coverage(sig_cal, err),
        "rmse": float(np.sqrt(np.mean(err ** 2))), "n": int(len(err)),
    })
    save("calib_v3_%s.json" % tag, out)
    return out


def stage_auc():
    """Held-out AUC: prior trained on seed-0 training split, evaluated on the
    independent test splits of two different seeds (never seen in training)."""
    from sklearn.metrics import roc_auc_score
    from legs_isac import pipeline as P
    out = {}
    env0, tr0, te0 = env_by(s=0)
    Xs, ys = [], []
    for s in tr0:
        lab = P.pseudo_labels(s["ms"], s["pts"], env0.walls)
        Xs.append(s["feats"]); ys.append(lab)
    X = np.concatenate(Xs); y = np.concatenate(ys)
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
                z.append(m[i]); lab.append(1.0 if np.linalg.norm(p - s["gt"]) < 1.0 else 0.0)
        z = np.asarray(z); lab = np.asarray(lab)
        out[tag] = dict(auc=float(roc_auc_score(lab, z)), pos_rate=float(lab.mean()), n=int(len(lab)))

    auc_on(te0[:80], "heldout_seed0")
    env1, tr1, te1 = env_by(s=1)
    auc_on(te1[:80], "heldout_seed1")
    auc_on(tr0[:40], "train_sample")   # for transparency: the value wrongly reported before
    save("auc_v3.json", out)


if __name__ == "__main__":
    stages = sys.argv[1:] or ["base"]
    for st in stages:
        print("== stage", st, flush=True)
        if st == "base":
            stage_base(10)
        elif st == "calib":
            stage_calib(bp=0.25, n_seed=10, tag="main")
        elif st == "calib_bp":
            for bp in [0.05, 0.45]:
                stage_calib(bp=bp, n_seed=5, tag="bp%d" % int(bp * 100))
        elif st == "auc":
            stage_auc()
    print("done", flush=True)
