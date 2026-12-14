"""End-to-end experiments for LEGS-ISAC (LeArning on Geometry-Explained hypotheses).

python run_all.py [stage ...]   stage in {main, snr, blockage, fewshot, cross, calib, ablation, fig, all}
"""
import os, sys, json, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from legs_isac import channel, geom, pipeline
from legs_isac.model import MLPRegressor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(HERE, "..", "paper", "figures")
RES = os.path.join(HERE, "results")
os.makedirs(FIGS, exist_ok=True)
os.makedirs(RES, exist_ok=True)

plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": 0.25,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 300, "lines.linewidth": 1.2})

MAIN_BLOCK = 0.25
INFER_KW = dict(topk=1, rerank=False, fuse=None, path_aware=True)
CACHE = {}


def env_by(name, snr=10.0, bp=MAIN_BLOCK):
    key = (name, snr, bp)
    if key not in CACHE:
        env = channel.ENVS[name](block_prob=bp)
        tr = pipeline.build_dataset(env, 500, seed=11 + int(bp * 100), snr_ref_db=snr)
        te = pipeline.build_dataset(env, 220, seed=77 + int(bp * 100), snr_ref_db=snr)
        CACHE[key] = (env, tr, te)
    return CACHE[key]


def train_scorer(train, walls, n_label=10, use_ssl=True, epochs=350, seed=0,
                 n_models=3, pos_weight=5.0):
    Xs, ys = [], []
    for i, s in enumerate(train):
        lab = (pipeline.pseudo_labels(s["ms"], s["pts"], walls) if use_ssl
               else np.zeros(len(s["pts"]), np.float32))
        if i < n_label:
            lab = np.maximum(lab, pipeline.supervised_labels(s["pts"], s["gt"]))
        Xs.append(s["feats"]); ys.append(lab)
    X = np.concatenate(Xs); y = np.concatenate(ys)
    sc = pipeline.HypothesisScorer(X.shape[1], n_models=n_models, seed=seed)
    for i, m in enumerate(sc.models):
        m.fit(X, y, epochs=epochs, rng=np.random.default_rng(100 + i), pos_weight=pos_weight)
    return sc


def eval_ours(env, test, scorer, **kw):
    args = dict(INFER_KW); args.update(kw)
    errs, sig = [], []
    for s in test:
        p, sg = pipeline.infer(env, s, scorer, **args)
        errs.append(np.linalg.norm(p - s["gt"])); sig.append(sg)
    return pipeline.summarize(errs, sig)


def eval_fn(env, test, fn):
    return pipeline.summarize([np.linalg.norm(fn(s) - s["gt"]) for s in test])


def save(name, obj):
    json.dump(obj, open(os.path.join(RES, name), "w", encoding="utf-8"), indent=1)
    print("saved", name, flush=True)


# ---------------------------------------------------------------------- main
def stage_main():
    env, tr, te = env_by("office")
    res = {}
    res["LS-ToA"] = eval_fn(env, te, lambda s: geom.ls_toa(s["ms"], env.anchors[:, :2]))
    res["RANSAC-ML"] = eval_fn(env, te, lambda s: geom.ransac_multilateration(
        s["ms"], env.anchors[:, :2], seed=1))
    res["KNN-fingerprint"] = eval_fn(env, te, lambda s: pipeline.infer_knn(tr, s, k=10))

    Xtr = np.stack([s["summary"] for s in tr[:600]]); Ytr = np.stack([s["gt"] for s in tr[:600]])
    reg = MLPRegressor(Xtr.shape[1], seed=0).fit(Xtr, Ytr, epochs=200)
    res["MLP-fingerprint"] = eval_fn(env, te, lambda s: reg.predict(s["summary"][None, :])[0])

    t0 = time.time(); sc10 = train_scorer(tr, env.walls, 10, True); t_train = time.time() - t0
    sc0 = train_scorer(tr, env.walls, 0, True)
    sc_ns = train_scorer(tr, env.walls, 10, False)
    res["Ours (no SSL)"] = eval_ours(env, te, sc_ns)
    res["Ours (0 label)"] = eval_ours(env, te, sc0)
    res["Ours (10 labels)"] = eval_ours(env, te, sc10)
    res["Ours (top-1 only)"] = eval_ours(env, te, sc10, topk=1, fuse=None)
    res["_train_s"] = round(t_train, 2)

    t0 = time.time()
    for s in te[:100]:
        pipeline.infer(env, s, sc10, **INFER_KW)
    res["_ms_per_sample"] = round(1000 * (time.time() - t0) / 100, 1)
    t0 = time.time()
    for s in te[:100]:
        geom.ls_toa(s["ms"], env.anchors[:, :2])
    res["_ms_ls"] = round(1000 * (time.time() - t0) / 100, 2)
    print(json.dumps({k: ({kk: round(vv, 3) for kk, vv in v.items()} if isinstance(v, dict) else v)
                      for k, v in res.items()}, indent=1), flush=True)
    save("main.json", res)

    curves = {}
    curves["LS-ToA"] = [np.linalg.norm(geom.ls_toa(s["ms"], env.anchors[:, :2]) - s["gt"]) for s in te]
    curves["RANSAC-ML"] = [np.linalg.norm(geom.ransac_multilateration(
        s["ms"], env.anchors[:, :2], seed=1) - s["gt"]) for s in te]
    curves["KNN"] = [np.linalg.norm(pipeline.infer_knn(tr, s, 10) - s["gt"]) for s in te]
    curves["MLP-fp"] = [np.linalg.norm(reg.predict(s["summary"][None, :])[0] - s["gt"]) for s in te]
    curves["Ours-0"] = [np.linalg.norm(pipeline.infer(env, s, sc0, **INFER_KW)[0] - s["gt"]) for s in te]
    curves["Ours-10"] = [np.linalg.norm(pipeline.infer(env, s, sc10, **INFER_KW)[0] - s["gt"]) for s in te]
    json.dump({k: [float(x) for x in v] for k, v in curves.items()},
              open(os.path.join(RES, "cdf.json"), "w"))
    fig, ax = plt.subplots(figsize=(3.2, 2.3))
    sty = {"LS-ToA": ("--", "#8c8c8c"), "RANSAC-ML": ("-.", "#e0a03c"), "KNN": (":", "#8fa8cf"),
           "MLP-fp": ("-", "#a06060"), "Ours-0": ("-", "#4a8c6f"), "Ours-10": ("-", "#1f4e79")}
    for k, v in curves.items():
        e = np.sort(np.array(v)[np.isfinite(v)])
        ax.plot(e, np.linspace(0, 1, len(e)), sty[k][0], color=sty[k][1], label=k)
    ax.axvline(1.0, color="k", lw=0.6, ls=":", alpha=0.6)
    ax.set_xlim(0, 8); ax.set_xlabel("Position error (m)"); ax.set_ylabel("CDF")
    ax.legend(fontsize=6, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "cdf.pdf")); plt.close(fig)


# ------------------------------------------------------------------ SNR sweep
def stage_snr():
    out = {}
    for snr in [0, 5, 10, 15, 20]:
        env, tr, te = env_by("office", snr=snr)
        sc = train_scorer(tr, env.walls, 10, True)
        out[str(snr)] = {
            "LS-ToA": eval_fn(env, te, lambda s: geom.ls_toa(s["ms"], env.anchors[:, :2])),
            "RANSAC-ML": eval_fn(env, te, lambda s: geom.ransac_multilateration(
                s["ms"], env.anchors[:, :2], seed=1)),
            "KNN": eval_fn(env, te, lambda s: pipeline.infer_knn(tr, s, 10)),
            "Ours": eval_ours(env, te, sc)}
        print(snr, {k: round(v["rmse"], 2) for k, v in out[str(snr)].items()}, flush=True)
    save("snr.json", out)
    fig, ax = plt.subplots(figsize=(3.1, 2.2))
    xs = [int(k) for k in out]
    for m, c, lab in [("LS-ToA", "#8c8c8c", "LS-ToA"), ("RANSAC-ML", "#e0a03c", "RANSAC-ML"),
                      ("KNN", "#8fa8cf", "KNN"), ("Ours", "#1f4e79", "Ours")]:
        ax.plot(xs, [out[str(x)][m]["rmse"] for x in xs], marker="o", ms=3, color=c, label=lab)
    ax.set_yscale("log"); ax.set_xlabel("Anchor SNR (dB)"); ax.set_ylabel("RMSE (m)")
    ax.legend(fontsize=6, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "snr.pdf")); plt.close(fig)


# ------------------------------------------------------------- blockage sweep
def stage_blockage():
    out = {}
    for bp in [0.05, 0.15, 0.25, 0.35, 0.45]:
        env, tr, te = env_by("office", bp=bp)
        sc = train_scorer(tr, env.walls, 10, True)
        out[str(bp)] = {
            "LS-ToA": eval_fn(env, te, lambda s: geom.ls_toa(s["ms"], env.anchors[:, :2])),
            "RANSAC-ML": eval_fn(env, te, lambda s: geom.ransac_multilateration(
                s["ms"], env.anchors[:, :2], seed=1)),
            "KNN": eval_fn(env, te, lambda s: pipeline.infer_knn(tr, s, 10)),
            "Ours": eval_ours(env, te, sc)}
        print(bp, {k: (round(v["rmse"], 2), round(v["acc1m"], 3)) for k, v in out[str(bp)].items()},
              flush=True)
    save("blockage.json", out)
    fig, axes = plt.subplots(1, 2, figsize=(5.2, 2.2))
    xs = [float(k) for k in out]
    for m, c, lab in [("LS-ToA", "#8c8c8c", "LS-ToA"), ("RANSAC-ML", "#e0a03c", "RANSAC-ML"),
                      ("KNN", "#8fa8cf", "KNN"), ("Ours", "#1f4e79", "Ours")]:
        axes[0].plot(xs, [out[str(x)][m]["rmse"] for x in xs], marker="o", ms=3, color=c, label=lab)
        axes[1].plot(xs, [out[str(x)][m]["acc1m"] for x in xs], marker="o", ms=3, color=c, label=lab)
    axes[0].set_yscale("log"); axes[0].set_xlabel("Blockage probability")
    axes[0].set_ylabel("RMSE (m)")
    axes[1].set_xlabel("Blockage probability"); axes[1].set_ylabel("Accuracy @1 m")
    axes[1].set_ylim(0, 1)
    axes[0].legend(fontsize=5, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "blockage.pdf")); plt.close(fig)


# --------------------------------------------------------------- label budget
def stage_fewshot():
    env, tr, te = env_by("office")
    labs = [0, 5, 10, 25, 50, 100]
    out = {"Ours": {}, "Ours (no self-supervision)": {}, "MLP-fingerprint": {}}
    for L in labs:
        out["Ours"][str(L)] = eval_ours(env, te, train_scorer(tr, env.walls, L, True))["rmse"]
        out["Ours (no self-supervision)"][str(L)] = eval_ours(
            env, te, train_scorer(tr, env.walls, L, False))["rmse"]
        n = max(L * 30, 40)
        X = np.stack([s["summary"] for s in tr[:n]]); Y = np.stack([s["gt"] for s in tr[:n]])
        reg = MLPRegressor(X.shape[1], seed=1).fit(X, Y, epochs=200)
        out["MLP-fingerprint"][str(L)] = eval_fn(
            env, te, lambda s: reg.predict(s["summary"][None, :])[0])["rmse"]
        print(L, {k: round(v[str(L)], 2) for k, v in out.items()}, flush=True)
    save("fewshot.json", out)
    fig, ax = plt.subplots(figsize=(3.1, 2.2))
    for k, mk, c in [("Ours", "o", "#1f4e79"), ("Ours (no self-supervision)", "s", "#4a8c6f"),
                     ("MLP-fingerprint", "^", "#a06060")]:
        ax.semilogy([max(l, 3) for l in labs], [out[k][str(l)] for l in labs], marker=mk, ms=3,
                    color=c, label=k)
    ax.set_xlabel("Number of labelled targets"); ax.set_ylabel("RMSE (m)")
    ax.legend(fontsize=6, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "fewshot.pdf")); plt.close(fig)


# ------------------------------------------------------------------ cross env
def stage_cross():
    envA, trA, _ = env_by("office")
    scA = train_scorer(trA, envA.walls, 10, True)
    out = {}
    for tgt in ["office", "corridor", "hall"]:
        envB, trB, teB = env_by(tgt)
        out[tgt] = {"zero-shot": eval_ours(envB, teB, scA),
                    "in-domain": eval_ours(envB, teB, train_scorer(trB, envB.walls, 10, True)),
                    "LS-ToA": eval_fn(envB, teB, lambda s: geom.ls_toa(s["ms"], envB.anchors[:, :2]))}
        print(tgt, {k: round(v["rmse"], 2) for k, v in out[tgt].items()}, flush=True)
    save("cross.json", out)
    fig, ax = plt.subplots(figsize=(3.1, 2.2))
    names = list(out); x = np.arange(len(names)); wd = 0.26
    ax.bar(x - wd, [out[n]["LS-ToA"]["rmse"] for n in names], wd, label="LS-ToA", color="#c8c8c8")
    ax.bar(x, [out[n]["zero-shot"]["rmse"] for n in names], wd, label="Zero-shot", color="#4a8c6f")
    ax.bar(x + wd, [out[n]["in-domain"]["rmse"] for n in names], wd, label="In-domain", color="#1f4e79")
    ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylabel("RMSE (m)")
    ax.legend(fontsize=6, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "cross.pdf")); plt.close(fig)


# ------------------------------------------------------------ calibration etc
def stage_calib():
    env, tr, te = env_by("office")
    sc = train_scorer(tr, env.walls, 10, True)
    errs, sig = [], []
    for s in te:
        p, sg = pipeline.infer(env, s, sc, **INFER_KW)
        errs.append(np.linalg.norm(p - s["gt"])); sig.append(sg)
    e = np.array(errs); sg = np.array(sig); z = e / sg
    radii = [0.5, 1, 1.5, 2, 3, 4, 5, 7]
    res = {"cov68": float((z <= 1.515).mean()), "cov90": float((z <= 2.146).mean()),
           "mean_sigma": float(sg.mean()), "rmse": float(np.sqrt((e ** 2).mean())),
           "curve": [[float(r), float((e <= r).mean())] for r in radii],
           "rank_corr": float(np.corrcoef(np.argsort(np.argsort(sg)),
                                          np.argsort(np.argsort(e)))[0, 1])}
    save("calib.json", res)
    print(json.dumps(res, indent=1), flush=True)
    fig, ax = plt.subplots(figsize=(2.7, 2.2))
    ax.plot([c[0] for c in res["curve"]], [c[1] for c in res["curve"]], "o-", ms=3, color="#1f4e79",
            label="ours")
    ax.plot([0, 7], [0, 1], "k--", lw=0.6)
    ax.set_xlabel("Prediction radius (m)"); ax.set_ylabel("Empirical coverage")
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "calib.pdf")); plt.close(fig)


def stage_ablation():
    env, tr, te = env_by("office")
    out = {"full": eval_ours(env, te, train_scorer(tr, env.walls, 10, True))}
    out["w/o self-supervision"] = eval_ours(env, te, train_scorer(tr, env.walls, 10, False))
    out["w/o multi-hypothesis refine"] = eval_ours(
        env, te, train_scorer(tr, env.walls, 10, True), topk=1, fuse=None)
    out["single network"] = eval_ours(env, te, train_scorer(tr, env.walls, 10, True, n_models=1))
    out["w/o mutual-exclusion fusion"] = eval_ours(
        env, te, train_scorer(tr, env.walls, 10, True), fuse=None)
    save("ablation.json", out)
    print({k: (round(v["rmse"], 2), round(v["acc1m"], 3)) for k, v in out.items()}, flush=True)


def stage_fig():
    env, tr, te = env_by("office")
    fig, ax = plt.subplots(figsize=(3.2, 2.3)); ax.set_aspect("equal")
    W, H = env.size[0], env.size[1]
    ax.plot([0, W, W, 0, 0], [0, 0, H, H, 0], "k-", lw=0.9)
    for p in env.pillars:
        ax.add_patch(plt.Circle((p[0], p[1]), p[2] * 3, color="#d9d9d9", zorder=1))
    ax.scatter(env.anchors[:, 0], env.anchors[:, 1], marker="^", s=45, color="#1f4e79",
               label="ISAC pRRU", zorder=6)
    s = te[0]
    ax.scatter(*s["gt"], marker="*", s=110, color="#c0392b", label="target", zorder=7)
    for a in env.anchors[:, :2]:
        ax.plot([a[0], s["gt"][0]], [a[1], s["gt"][1]], "-", color="#4a8c6f", lw=0.6, alpha=0.7)
    ax.scatter(s["pts"][:, 0], s["pts"][:, 1], s=8, color="#e0a03c", alpha=0.75,
               label="delay-angle hypotheses", zorder=5)
    ax.set_xlim(-1, W + 1); ax.set_ylim(-1, H + 1)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    ax.legend(fontsize=5, frameon=False, loc="upper center", ncol=3)
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, "env.pdf")); plt.close(fig)
    print("fig env done", flush=True)


STAGES = {"main": stage_main, "snr": stage_snr, "blockage": stage_blockage,
          "fewshot": stage_fewshot, "cross": stage_cross, "calib": stage_calib,
          "ablation": stage_ablation, "fig": stage_fig}

if __name__ == "__main__":
    args = sys.argv[1:] or ["all"]
    if args == ["all"]:
        args = ["fig", "main", "snr", "blockage", "fewshot", "cross", "calib", "ablation"]
    for a in args:
        print(f"=== stage {a} ===", flush=True)
        t = time.time(); STAGES[a]()
        print(f"--- {a} done in {time.time() - t:.1f}s", flush=True)
