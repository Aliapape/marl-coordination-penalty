"""Aggregate per-run learning curves into final-performance tables and pairwise tests."""
import os, json, glob, itertools
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu

HERE = os.path.dirname(os.path.abspath(__file__))
ALGOS = ["iql", "vdn", "qmix", "ippo", "mappo"]
METRIC = {"spread": "return", "predprey_easy": "capture_rate", "predprey_hard": "capture_rate"}
rng = np.random.default_rng(0)

def boot_ci(x, n=10_000):
    x = np.asarray(x, float)
    if np.allclose(x, x[0]): return x[0], x[0]
    m = rng.choice(x, (n, len(x)), replace=True).mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)

def holm(p):
    p = np.asarray(p); o = np.argsort(p); adj = np.empty_like(p); run = 0
    for k, i in enumerate(o):
        run = max(run, min(1, (len(p) - k) * p[i])); adj[i] = run
    return adj

def load():
    rows = []
    for f in glob.glob(os.path.join(HERE, "runs", "*.json")):
        name = os.path.basename(f)[:-5]
        env, algo, s = name.rsplit("_", 2)
        if env not in METRIC: continue
        c = json.load(open(f))
        rec = dict(env=env, algo=algo, seed=int(s[1:]), n_evals=len(c), wall_s=c[-1]["wall_s"])
        for k in ("return", "capture_rate", "final_landmark_dist"):
            if k in c[-1]:
                v = np.array([e[k] for e in c])
                rec[f"final_{k}"] = v[-3:].mean(); rec[f"auc_{k}"] = v.mean()
        rows.append(rec)
    return pd.DataFrame(rows)

def summarise(df):
    tab, tests = [], []
    for env, g in df.groupby("env"):
        for algo in ALGOS:
            h = g[g.algo == algo]
            if h.empty: continue
            r = dict(env=env, algo=algo, n=len(h), wall_min=h.wall_s.mean() / 60)
            for k in ("return", "capture_rate", "final_landmark_dist"):
                col = f"final_{k}"
                if col in h and h[col].notna().all():
                    lo, hi = boot_ci(h[col]); r[f"{k}_mean"] = h[col].mean(); r[f"{k}_lo"] = lo; r[f"{k}_hi"] = hi
                    r[f"{k}_auc"] = h[f"auc_{k}"].mean()
            tab.append(r)
        m = f"final_{METRIC[env]}"
        pairs = [(a, b) for a, b in itertools.combinations(ALGOS, 2) if (g.algo == a).any() and (g.algo == b).any()]
        ps = []
        for a, b in pairs:
            x, y = g[g.algo == a][m].values, g[g.algo == b][m].values
            p = 1.0 if (np.allclose(x, x[0]) and np.allclose(y, x[0])) else mannwhitneyu(x, y, alternative="two-sided").pvalue
            ps.append(p); tests.append(dict(env=env, a=a, b=b, mean_a=x.mean(), mean_b=y.mean(), p=p))
        if ps:
            adj = holm(ps)
            for t, pa in zip(tests[-len(ps):], adj): t["p_holm"] = pa
    return pd.DataFrame(tab), pd.DataFrame(tests)

if __name__ == "__main__":
    df = load(); df.to_csv(os.path.join(HERE, "per_run_final.csv"), index=False)
    tab, tests = summarise(df)
    tab.to_csv(os.path.join(HERE, "summary_final.csv"), index=False); tests.to_csv(os.path.join(HERE, "pairwise_tests.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(tab.round(3).to_string(index=False)); print(tests.round(4).to_string(index=False))
