"""Resumable runner: trains every (env, algo, seed) not yet saved in marl/runs/."""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import marl_lib as M, torch
torch.set_num_threads(2)
BUDGET = {"spread": 2_000_000, "predprey_easy": 1_000_000, "predprey_hard": 1_000_000}
EVAL = {"spread": 50_000, "predprey_easy": 25_000, "predprey_hard": 25_000}
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")
os.makedirs(out, exist_ok=True)
envs = sys.argv[1].split(",") if len(sys.argv) > 1 else list(BUDGET)
for env in envs:
    for seed in range(5):
        for algo in ("iql", "vdn", "qmix", "ippo", "mappo"):
            f = os.path.join(out, f"{env}_{algo}_s{seed}.json")
            if os.path.exists(f): continue
            t0 = time.time()
            curve, _ = M.run(env, algo, seed, BUDGET[env], eval_every=EVAL[env])
            json.dump(curve, open(f + ".tmp", "w")); os.replace(f + ".tmp", f)
            print(env, algo, seed, f"{time.time()-t0:.0f}s", {k: round(v, 3) for k, v in curve[-1].items() if k not in ("wall_s",)}, flush=True)
