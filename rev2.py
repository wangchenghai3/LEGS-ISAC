"""Revision experiments v2 -- LEGS-ISAC.

Main method: full-path, mode-attributed robust refinement (label-free) with an
optional self-supervised prior.  Everything is evaluated over multiple seeds with
paired bootstrap significance tests.

Usage: python rev2.py [stage ...]
"""
import os, sys, json, time
import numpy as np
from scipy.optimize import least_squares, minimize

CODE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, CODE)
from legs_isac import channel, geom, pipeline
from legs_isac.model import MLPRegressor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIGS = os.path.join(CODE, "..", "paper", "figures")
RES = os.path.join(CODE, "results_v2")
os.makedirs(FIGS, exist_ok=True)
os.makedirs(RES, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.22,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 300})
CACHE = {}

def save(name, obj):
    with open(os.path.join(RES, name), "w", encoding="utf-8") as f:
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

# ------------------------------------------------------------------ core solver
def refine(ms, sel, p0, walls, iters=4, mode_aware=True, loss="huber", f_scale=0.25,
           pweight=None, sub=None):
    sel = np.asarray(sel, bool)
    p = np.asarray(p0, float).copy()
    if sel.sum() < 3:
        return p, 1e3, 0
    rms, nsup = 1e3, 0
    a0 = ms.a[sel]
    r0 = ms.r[sel]
    w0 = 1.0 / np.maximum(ms.sr[sel] ** 2, 1e-6)
    if pweight is not None:
        w0 = w0 * np.asarray(pweight, float)[sel]
    w0 = w0 / w0.max()
    for _ in range(iters):
        if mode_aware:
            res, mode = geom.explain_residual(p, ms, walls)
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
    if mode_aware:
        res, mode = geom.explain_residual(p, ms, walls)
    else:
        res, mode = geom.explain_residual(p, ms, walls)
    nsup = int(sum(1 for ai in np.unique(ms.anchor_idx[sel])
                   if np.any((ms.anchor_idx[sel] == ai) & (res[sel] < 3.0))))
    return p, rms, nsup

def ours(env, s, iters=4, mode_aware=True, loss="huber", pweight=None, sel=None,
         n_anchor_paths=None):
    ms = s["ms"]
    keep = np.ones(len(ms), bool) if sel is None else np.asarray(sel, bool)
    if n_anchor_paths is not None:      # keep only the first n paths of each anchor
        keep = np.zeros(len(ms), bool)
        for ai in np.unique(ms.anchor_idx):
            m = np.where(ms.anchor_idx == ai)[0][:n_anchor_paths]
            keep[m] = True
    p0 = np.asarray(ms.anchors, float).mean(0)
    return refine(ms, keep, p0, env.walls, iters=iters, mode_aware=mode_aware,
                  loss=loss, pweight=pweight)

# ------------------------------------------------------------------ baselines
def bl_geo_maxsupport(env, s, tau=3.0):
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

def bl_learned_single(env, s, sc):
    mean_s, _ = sc.score(s["feats"])
    j = int(np.argmax(mean_s))
    sel = np.zeros(len(s["ms"]), bool)
    for ai in np.unique(s["ms"].anchor_idx):
        m = np.where(s["ms"].anchor_idx == ai)[0]
        ok = m[mean_s[m] >= 0.5]
        if len(ok):
            sel[m[np.argmax(mean_s[m])]] = True
    p, _, _ = refine(s["ms"], sel if sel.sum() >= 3 else np.ones(len(s["ms"]), bool),
                     s["pts"][j], env.walls)
    return p

def eval_fn(te, fn):
    e = []
    for s in te:
        p = np.asarray(fn(s), float)
        e.append(float(np.linalg.norm(p - s["gt"])) if np.all(np.isfinite(p)) else 50.0)
    return np.array(e)

def eval_ours(env, te, **kw):
    e, st = [], []
    for s in te:
        p, rms, nsup = ours(env, s, **kw)
        e.append(float(np.linalg.norm(p - s["gt"]))); st.append((rms, nsup))
    return np.array(e), np.array(st)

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

def agg(rows):
    out = {}
    for k in ["rmse", "mae", "median", "p90", "acc1m"]:
        v = np.array([r[k] for r in rows], float)
        out[k] = [float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0]
    return out

# ------------------------------------------------------------------ scorers
def train_prior(train, walls, n_label=0, use_ssl=True, seed=0, label_mode="pseudo"):
    Xs, ys = [], []
    for i, s in enumerate(train):
        if label_mode == "algo":
            p_alg = geom.ls_toa(s["ms"], s["ms"].anchors)
            if not np.all(np.isfinite(p_alg)):
                p_alg = np.asarray(s["ms"].anchors, float).mean(0)
            lab = pipeline.supervised_labels(s["pts"], np.asarray(p_alg, float))
        else:
            lab = (pipeline.pseudo_labels(s["ms"], s["pts"], walls) if use_ssl
                   else np.zeros(len(s["pts"]), np.float32))
            if i < n_label:
                lab = np.maximum(lab, pipeline.supervised_labels(s["pts"], s["gt"]))
        Xs.append(s["feats"]); ys.append(lab)
    X = np.concatenate(Xs); y = np.concatenate(ys)
    sc = pipeline.HypothesisScorer(X.shape[1], n_models=3, seed=3 + 7 * seed)
    for i, m in enumerate(sc.models):
        m.fit(X, y, epochs=350, rng=np.random.default_rng(11 + 1000 * seed + i),
              pos_weight=5.0)
    return sc, float(y.mean())

def prior_auc(train, walls, seed=0, n=40):
    sc, _ = train_prior(train, walls, seed=seed)
    z, y = [], []
    for s in train[:n]:
        m, _ = sc.score(s["feats"])
        m = (m - m.min()) / (float(m.max() - m.min()) + 1e-9)
        for i, p in enumerate(s["pts"]):
            z.append(m[i]); y.append(1.0 if np.linalg.norm(p - s["gt"]) < 1.0 else 0.0)
    z = np.asarray(z); y = np.asarray(y)
    if y.sum() == 0 or y.sum() == len(y):
        return 0.5, float(y.mean())
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, z)), float(y.mean())

# ------------------------------------------------------------------ stages
def stage_main(n_seed=10):
    names = ["LS-ToA", "RANSAC-ML", "MaxSupport-Geo", "KNN-fp", "MLP-fp", "Ours"]
    per = {k: [] for k in names}; pooled = {k: [] for k in names}
    seed0 = {}
    for sd in range(n_seed):
        t0 = time.time()
        env, tr, te = env_by(s=sd)
        e = {}
        e["LS-ToA"] = eval_fn(te, lambda s: geom.ls_toa(s["ms"], s["ms"].anchors))
        e["RANSAC-ML"] = eval_fn(te, lambda s: geom.ransac_multilateration(
            s["ms"], env.anchors[:, :2], seed=1))
        e["MaxSupport-Geo"] = eval_fn(te, lambda s: bl_geo_maxsupport(env, s))
        Xtr = np.stack([s["summary"] for s in tr]); Ytr = np.stack([s["gt"] for s in tr])
        reg = MLPRegressor(Xtr.shape[1], seed=0).fit(Xtr, Ytr, epochs=200)
        e["MLP-fp"] = eval_fn(te, lambda s: reg.predict(s["summary"][None, :])[0])
        e["KNN-fp"] = eval_fn(te, lambda s: pipeline.infer_knn(tr, s, k=10))
        e["Ours"], st = eval_ours(env, te)
        for k in names:
            per[k].append(mets(e[k])); pooled[k].append(e[k])
        if sd == 0:
            seed0 = {k: [float(x) for x in e[k]] for k in names}
        print("seed %d %.0fs " % (sd, time.time() - t0) +
              " ".join("%s=%.2f/%.3f" % (k, per[k][-1]["rmse"], per[k][-1]["acc1m"])
                       for k in names), flush=True)
    pooled = {k: np.concatenate(v) for k, v in pooled.items()}
    out = {"n_seed": n_seed, "per_method": {k: agg(per[k]) for k in names},
           "pooled": {k: mets(pooled[k]) for k in names},
           "paired_vs_ours": {k: pair_boot(pooled["Ours"], pooled[k]) for k in names if k != "Ours"},
           "cdf_seed0": seed0, "per_seed": per}
    save("main_v2.json", out)
    np.save(os.path.join(RES, "resid.npy"), np.array([st[i][0] for i in range(len(st))]))
    np.save(os.path.join(RES, "nsup.npy"), np.array([st[i][1] for i in range(len(st))]))

def stage_sweep(n_seed=5):
    outb, outs = {}, {}
    for bp in [0.05, 0.15, 0.25, 0.35, 0.45]:
        acc = {}
        for sd in range(n_seed):
            env, tr, te = env_by(bp=bp, s=sd)
            e = {"LS-ToA": eval_fn(te, lambda s: geom.ls_toa(s["ms"], s["ms"].anchors)),
                 "RANSAC-ML": eval_fn(te, lambda s: geom.ransac_multilateration(
                     s["ms"], env.anchors[:, :2], seed=1)),
                 "MaxSupport-Geo": eval_fn(te, lambda s: bl_geo_maxsupport(env, s)),
                 "KNN-fp": eval_fn(te, lambda s: pipeline.infer_knn(tr, s, k=10))}
            e["Ours"], _ = eval_ours(env, te)
            for k, v in e.items():
                acc.setdefault(k, []).append(mets(v))
        outb[str(bp)] = {k: agg(v) for k, v in acc.items()}
        print("bp", bp, {k: (round(v["rmse"][0], 2), round(v["acc1m"][0], 3))
                         for k, v in outb[str(bp)].items()}, flush=True)
    save("blockage_v2.json", outb)
    for snr in [0, 5, 10, 15, 20]:
        acc = {}
        for sd in range(n_seed):
            env, tr, te = env_by(snr=snr, s=sd)
            e = {"LS-ToA": eval_fn(te, lambda s: geom.ls_toa(s["ms"], s["ms"].anchors)),
                 "RANSAC-ML": eval_fn(te, lambda s: geom.ransac_multilateration(
                     s["ms"], env.anchors[:, :2], seed=1)),
                 "MaxSupport-Geo": eval_fn(te, lambda s: bl_geo_maxsupport(env, s)),
                 "KNN-fp": eval_fn(te, lambda s: pipeline.infer_knn(tr, s, k=10))}
            e["Ours"], _ = eval_ours(env, te)
            for k, v in e.items():
                acc.setdefault(k, []).append(mets(v))
        outs[str(snr)] = {k: agg(v) for k, v in acc.items()}
        print("snr", snr, {k: (round(v["rmse"][0], 2), round(v["acc1m"][0], 3))
                           for k, v in outs[str(snr)].items()}, flush=True)
    save("snr_v2.json", outs)

def stage_abl(n_seed=5):
    V = ["Ours", "w/o mode attribution", "w/o robust loss", "single iteration",
         "first path per anchor", "single-hypothesis + learned prior",
         "learned prior weights", "algo-supervised prior", "w/o self-supervision prior",
         "top-5 candidates fused"]
    acc = {k: [] for k in V}
    for sd in range(n_seed):
        env, tr, te = env_by(s=sd)
        sc0, _ = train_prior(tr, env.walls, seed=sd, n_label=0, use_ssl=True)
        scns, _ = train_prior(tr, env.walls, seed=sd, n_label=0, use_ssl=False)
        scal, _ = train_prior(tr, env.walls, seed=sd, label_mode="algo")
        row = {}
        row["Ours"] = eval_ours(env, te)[0]
        row["w/o mode attribution"] = eval_ours(env, te, mode_aware=False)[0]
        row["w/o robust loss"] = eval_ours(env, te, loss="linear")[0]
        row["single iteration"] = eval_ours(env, te, iters=1)[0]
        row["first path per anchor"] = eval_ours(env, te, n_anchor_paths=1)[0]
        row["single-hypothesis + learned prior"] = eval_fn(
            te, lambda s: bl_learned_single(env, s, sc0))
        row["learned prior weights"] = eval_fn(te, lambda s: ours(
            env, s, pweight=sc0.score(s["feats"])[0])[0])
        row["algo-supervised prior"] = eval_fn(te, lambda s: ours(
            env, s, pweight=scal.score(s["feats"])[0])[0])
        row["w/o self-supervision prior"] = eval_fn(te, lambda s: ours(
            env, s, pweight=scns.score(s["feats"])[0])[0])
        e = []
        for s in te:
            cs = []
            for j in np.argsort(-sc0.score(s["feats"])[0])[:5]:
                p, _, _ = refine(s["ms"], np.ones(len(s["ms"]), bool), s["pts"][j],
                                 env.walls)
                cs.append(p)
            e.append(float(np.linalg.norm(np.median(np.array(cs), 0) - s["gt"])))
        row["top-5 candidates fused"] = np.array(e)
        for k in V:
            acc[k].append(mets(row[k]))
        print("abl", sd, {k: round(acc[k][-1]["rmse"], 2) for k in V}, flush=True)
    save("ablation_v2.json", {k: agg(v) for k, v in acc.items()})

def stage_calib(n_seed=5):
    out = {}
    # raw residual statistics of the label-free solver
    errs, rms_v, nsup_v = [], [], []
    for sd in range(n_seed):
        env, tr, te = env_by(s=sd)
        e, st = eval_ours(env, te)
        errs.append(e); rms_v.append(st[:, 0]); nsup_v.append(st[:, 1])
    errs = np.concatenate(errs); rho = np.concatenate(rms_v); nsup = np.concatenate(nsup_v)

    def nll(par):
        k, c = np.exp(par[0]), np.exp(par[1])
        sg = k * rho + c
        return float(np.mean(np.log(sg) + 0.5 * (errs / sg) ** 2))

    # calibration set: 10 labelled targets from the first training split
    env, tr, te = env_by(s=0)
    ce, cr = [], []
    for s in tr[:10]:
        p, rms, _ = ours(env, s)
        ce.append(float(np.linalg.norm(p - s["gt"]))); cr.append(rms)
    ce = np.array(ce); cr = np.array(cr)
    def nll_cal(par):
        k, c = np.exp(par[0]), np.exp(par[1])
        sg = k * cr + c
        return float(np.mean(np.log(sg) + 0.5 * (ce / sg) ** 2))
    best = minimize(nll_cal, np.log([1.5, 0.3]), method="Nelder-Mead")
    k, c = np.exp(best.x)
    print("calibration k=%.3f c=%.3f" % (k, c), flush=True)
    sig = k * rho + c

    def cal(e, sg):
        z = e / np.maximum(sg, 1e-6)
        zs = np.linspace(0.05, 2.5, 25)
        pred = 1 - np.exp(-0.5 * zs ** 2)
        emp = np.array([(e <= z * sg).mean() for z in zs])
        return dict(cov68=float((z <= 1.515).mean()), cov90=float((z <= 2.146).mean()),
                    cov50=float((z <= 1.1774).mean()),
                    ece=float(np.mean(np.abs(pred - emp))),
                    mean_sigma=float(sg.mean()),
                    curve=dict(z=[float(x) for x in zs], nominal=[float(x) for x in pred],
                               empirical=[float(x) for x in emp]))
    out["uncalibrated"] = cal(errs, np.maximum(rho, 1e-3))
    out["calibrated"] = cal(errs, sig)
    out["k"], out["c"] = float(k), float(c)
    # calibration vs blockage (calibrated sigma)
    cv = {}
    for bp in [0.05, 0.25, 0.45]:
        ee, rr = [], []
        for sd in range(3):
            env, tr, te = env_by(bp=bp, s=sd)
            e, st = eval_ours(env, te)
            ee.append(e); rr.append(st[:, 0])
        d = cal(np.concatenate(ee), k * np.concatenate(rr) + c)
        cv[str(bp)] = {x: d[x] for x in ["cov68", "cov90", "ece", "mean_sigma"]}
        print("blockage", bp, {x: round(cv[str(bp)][x], 3) for x in cv[str(bp)]}, flush=True)
    out["by_blockage"] = cv
    save("calib_v2.json", out)
    fig, ax = plt.subplots(figsize=(2.9, 2.3))
    cur = out["calibrated"]["curve"]
    ax.plot(cur["nominal"], cur["empirical"], "o-", ms=2.6, color="#1f4e79", label="calibrated")
    cur = out["uncalibrated"]["curve"]
    ax.plot(cur["nominal"], cur["empirical"], "s--", ms=2.4, color="#a06060", label="raw residual scale")
    ax.plot([0, 1], [0, 1], "k--", lw=0.6, label="nominal")
    ax.set_xlabel("Nominal coverage"); ax.set_ylabel("Empirical coverage")
    ax.legend(fontsize=6, frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "calib.pdf")); plt.close(fig)

def stage_few(n_seed=5):
    labs = [0, 5, 10, 25, 50, 100]
    out = {"Ours (label-free)": {}, "Ours + L labels (prior weights)": {},
           "MLP-fingerprint": {}, "KNN-fingerprint": {}}
    for L in labs:
        acc = {k: [] for k in out}
        for sd in range(n_seed):
            env, tr, te = env_by(s=sd)
            acc["Ours (label-free)"].append(mets(eval_ours(env, te)[0]))
            if L > 0:
                sc, _ = train_prior(tr, env.walls, seed=sd, n_label=L)
                acc["Ours + L labels (prior weights)"].append(mets(eval_fn(
                    te, lambda s: ours(env, s, pweight=sc.score(s["feats"])[0])[0])))
            n = max(L * 5, 20)
            X = np.stack([s["summary"] for s in tr[:n]]); Y = np.stack([s["gt"] for s in tr[:n]])
            reg = MLPRegressor(X.shape[1], seed=1).fit(X, Y, epochs=200)
            acc["MLP-fingerprint"].append(mets(eval_fn(
                te, lambda s: reg.predict(s["summary"][None, :])[0])))
            acc["KNN-fingerprint"].append(mets(eval_fn(
                te, lambda s: pipeline.infer_knn(tr[:n], s, k=min(10, max(1, n - 1))))))
        for k in out:
            out[k][str(L)] = agg(acc[k]) if acc[k] else None
        print(L, {k: (round(out[k][str(L)]["rmse"][0], 2) if out[k][str(L)] else None)
                  for k in out}, flush=True)
    save("fewshot_v2.json", out)
    fig, ax = plt.subplots(figsize=(3.1, 2.2))
    for k, mk, col in [("Ours (label-free)", "o", "#1f4e79"),
                       ("MLP-fingerprint", "^", "#a06060"),
                       ("KNN-fingerprint", "s", "#4a8c6f")]:
        y = [out[k][str(L)]["rmse"][0] for L in labs if out[k][str(L)]]
        x = [max(L, 3) for L in labs if out[k][str(L)]]
        ax.semilogy(x, y, marker=mk, ms=2.8, color=col, label=k)
    ax.set_xlabel("Labelled targets used"); ax.set_ylabel("RMSE (m)")
    ax.legend(fontsize=6, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "fewshot.pdf")); plt.close(fig)

def stage_cross(n_seed=5):
    out = {}
    for sd in range(n_seed):
        for tgt in ["office", "corridor", "hall"]:
            env, tr, te = env_by(tgt, s=sd)
            d = out.setdefault(tgt, {})
            d.setdefault("Ours", []).append(mets(eval_ours(env, te)[0]))
            d.setdefault("LS-ToA", []).append(mets(eval_fn(
                te, lambda s: geom.ls_toa(s["ms"], s["ms"].anchors))))
            d.setdefault("MaxSupport-Geo", []).append(mets(eval_fn(
                te, lambda s: bl_geo_maxsupport(env, s))))
            d.setdefault("KNN-fp", []).append(mets(eval_fn(
                te, lambda s: pipeline.infer_knn(tr, s, k=10))))
        print("cross seed", sd, {t: round(out[t]["Ours"][-1]["rmse"], 2) for t in out}, flush=True)
    out = {t: {k: agg(v) for k, v in d.items()} for t, d in out.items()}
    save("cross_v2.json", out)
    fig, ax = plt.subplots(figsize=(3.2, 2.2))
    names = list(out); x = np.arange(len(names)); wd = 0.26
    ax.bar(x - wd, [out[n]["LS-ToA"]["rmse"][0] for n in names], wd, label="LS-ToA", color="#c8c8c8")
    ax.bar(x, [out[n]["KNN-fp"]["rmse"][0] for n in names], wd, label="KNN-fp", color="#8fa8cf")
    ax.bar(x + wd, [out[n]["Ours"]["rmse"][0] for n in names], wd, label="Ours", color="#1f4e79")
    ax.set_xticks(x); ax.set_xticklabels([n.capitalize() for n in names])
    ax.set_ylabel("RMSE (m)"); ax.legend(fontsize=6, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "cross.pdf")); plt.close(fig)

def stage_budget(n_seed=3):
    out = {}
    for iters in [1, 2, 4, 8]:
        rows = []
        for sd in range(n_seed):
            env, tr, te = env_by(s=sd)
            rows.append(mets(eval_ours(env, te, iters=iters)[0]))
        out[str(iters)] = agg(rows)
        print("iters", iters, {k: round(v, 2) for k, v in out[str(iters)].items()
                               if k in ("rmse", "acc1m")} if False else
              (round(out[str(iters)]["rmse"][0], 2), round(out[str(iters)]["acc1m"][0], 3)), flush=True)
    save("iters_v2.json", out)

def stage_speed():
    env, tr, te = env_by(s=0)
    t0 = time.time(); eval_ours(env, te); t_ours = 1000 * (time.time() - t0) / len(te)
    t0 = time.time()
    for s in te:
        geom.ls_toa(s["ms"], s["ms"].anchors)
    t_ls = 1000 * (time.time() - t0) / len(te)
    t0 = time.time()
    for s in te:
        geom.ransac_multilateration(s["ms"], env.anchors[:, :2], seed=1)
    t_ra = 1000 * (time.time() - t0) / len(te)
    t0 = time.time()
    for s in te:
        geom.explain_residual(np.asarray(s["gt"]), s["ms"], env.walls)
    t_ex = 1000 * (time.time() - t0) / len(te)
    t0 = time.time(); sc, _ = train_prior(tr, env.walls, seed=0); t_train = time.time() - t0
    auc, pos = prior_auc(tr, env.walls, seed=0)
    out = dict(ms_ours=float(t_ours), ms_ls=float(t_ls), ms_ransac=float(t_ra),
               ms_explain=float(t_ex), train_s=float(t_train), auc=auc, pos_rate=pos,
               mean_paths=float(np.mean([len(s["ms"]) for s in te])),
               mean_cand=float(np.mean([len(s["pts"]) for s in te])),
               n_test=len(te), n_train=len(tr))
    print(out, flush=True)
    save("speed_v2.json", out)

def stage_fig():
    d = json.load(open(os.path.join(RES, "main_v2.json"), encoding="utf-8"))
    c = d["cdf_seed0"]
    fig, ax = plt.subplots(figsize=(3.2, 2.3))
    for k, ls, col in [("LS-ToA", "--", "#8c8c8c"), ("KNN-fp", ":", "#8fa8cf"),
                       ("MaxSupport-Geo", "-.", "#a06060"), ("MLP-fp", "-", "#8c5a8c"),
                       ("RANSAC-ML", ":", "#e0a03c"), ("Ours", "-", "#1f4e79")]:
        e = np.sort(np.array([max(v, 1e-3) for v in c[k]]))
        ax.plot(e, np.linspace(0, 1, len(e)), ls, color=col, lw=1.1, label=k)
    ax.axvline(1.0, color="k", lw=0.6, ls=":", alpha=0.5)
    ax.set_xlim(0, 8); ax.set_xlabel("Position error (m)"); ax.set_ylabel("CDF")
    ax.legend(fontsize=5.5, frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "cdf.pdf")); plt.close(fig)

    b = json.load(open(os.path.join(RES, "blockage_v2.json"), encoding="utf-8"))
    xs = [float(k) for k in b]
    fig, axes = plt.subplots(1, 2, figsize=(5.4, 2.15))
    for m, col, lab in [("LS-ToA", "#8c8c8c", "LS-ToA"), ("RANSAC-ML", "#e0a03c", "RANSAC-ML"),
                        ("MaxSupport-Geo", "#a06060", "Max-support geo"),
                        ("KNN-fp", "#8fa8cf", "KNN-fp"), ("Ours", "#1f4e79", "Ours")]:
        mu = np.array([b[str(x)][m]["rmse"][0] for x in xs])
        sd = np.array([b[str(x)][m]["rmse"][1] for x in xs])
        axes[0].plot(xs, mu, marker="o", ms=2.8, color=col, label=lab)
        axes[0].fill_between(xs, mu - sd, mu + sd, color=col, alpha=0.16, lw=0)
        mu2 = np.array([b[str(x)][m]["acc1m"][0] for x in xs])
        sd2 = np.array([b[str(x)][m]["acc1m"][1] for x in xs])
        axes[1].plot(xs, mu2, marker="o", ms=2.8, color=col, label=lab)
        axes[1].fill_between(xs, mu2 - sd2, mu2 + sd2, color=col, alpha=0.16, lw=0)
    axes[0].set_yscale("log"); axes[0].set_xlabel("Blockage probability")
    axes[0].set_ylabel("RMSE (m)"); axes[1].set_xlabel("Blockage probability")
    axes[1].set_ylabel("Accuracy @1 m"); axes[1].set_ylim(0, 1)
    axes[0].legend(fontsize=5, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "blockage.pdf")); plt.close(fig)

    s = json.load(open(os.path.join(RES, "snr_v2.json"), encoding="utf-8"))
    xs = [int(k) for k in s]
    fig, ax = plt.subplots(figsize=(3.1, 2.2))
    for m, col, lab in [("LS-ToA", "#8c8c8c", "LS-ToA"), ("RANSAC-ML", "#e0a03c", "RANSAC-ML"),
                        ("MaxSupport-Geo", "#a06060", "Max-support geo"),
                        ("KNN-fp", "#8fa8cf", "KNN-fp"), ("Ours", "#1f4e79", "Ours")]:
        mu = np.array([s[str(x)][m]["rmse"][0] for x in xs])
        sd = np.array([s[str(x)][m]["rmse"][1] for x in xs])
        ax.plot(xs, mu, marker="o", ms=2.8, color=col, label=lab)
        ax.fill_between(xs, np.maximum(mu - sd, 1e-2), mu + sd, color=col, alpha=0.16, lw=0)
    ax.set_yscale("log"); ax.set_xlabel("Anchor SNR (dB)"); ax.set_ylabel("RMSE (m)")
    ax.legend(fontsize=5.5, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "snr.pdf")); plt.close(fig)
    print("figs done", flush=True)

STAGES = {"main": stage_main, "sweep": stage_sweep, "abl": stage_abl, "calib": stage_calib,
          "few": stage_few, "cross": stage_cross, "budget": stage_budget,
          "speed": stage_speed, "fig": stage_fig}

if __name__ == "__main__":
    for a in (sys.argv[1:] or ["main"]):
        print("=== stage", a, "===", flush=True)
        t = time.time(); STAGES[a]()
        print("--- %s %.1fs" % (a, time.time() - t), flush=True)
