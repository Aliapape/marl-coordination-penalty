# When Does Value Factorisation Fail? Cooperative MARL under Mis-Coordination Penalties

Code and complete per-run results for the study *"When Does Value Factorisation Fail? An Empirical Comparison of Independent, Factorised and Centralised-Critic Multi-Agent Reinforcement Learning under Mis-Coordination Penalties"* (Ali Sahib Radhi, manuscript in preparation).

## What the study does

- **Algorithms (5):** IQL, VDN, QMIX, IPPO and MAPPO, sharing one network architecture (two hidden layers of 64 ReLU units, parameter sharing with one-hot agent IDs).
- **Environments:** the climbing and penalty matrix games (Claus & Boutilier, 1998); cooperative navigation (a vectorised PyTorch re-implementation of MPE *simple_spread*); and a 10 × 10 two-predator predator–prey task with a mis-coordination penalty p = 1 (easy) and p = 3 (hard).
- **Budget:** 30k steps (matrix games), 2M (Spread), 1M (each predator–prey variant); five training seeds (0–4); greedy evaluation on 32 episodes with a held-out evaluation seed.
- **Statistics:** final performance = mean of the last three evaluations; 95% percentile-bootstrap CIs over seeds; two-sided Mann–Whitney U tests with Holm correction.

## Files

| File | Content |
|---|---|
| `marl_lib.py` | Environments (vectorised) and the five algorithms |
| `run_all.py` | Resumable runner. Writes one JSON learning curve per (environment, algorithm, seed) to `runs/` |
| `analyse.py` | Aggregates `runs/` into the CSV tables and runs the statistical tests |
| `runs/*.json` | Raw learning curves (125 runs: matrix games, Spread, predator–prey easy and hard) |
| `per_run_final.csv` | Final performance of every run |
| `summary_final.csv` | Mean, bootstrap CI and area under the learning curve per environment and algorithm |
| `pairwise_tests.csv` | Mann–Whitney U tests with Holm-adjusted p-values |
| `matrix_games.csv` | Greedy joint action and payoff for each matrix-game run |
| `matrix_games.png`, `marl_learning_curves.png` | Figures 1 and 2 of the manuscript |

## Reproducing

```bash
pip install -r requirements.txt
python run_all.py                     # all environments; or e.g. python run_all.py predprey_hard
python analyse.py                     # regenerates the CSV tables from runs/
```

`run_all.py` skips any run whose JSON file already exists in `runs/`. Delete `runs/` to rerun from scratch. All runs use the CPU (two threads).

## Licence

MIT. See `LICENSE`.
