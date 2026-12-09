"""Compact, vectorised cooperative MARL benchmark: environments + IQL / VDN / QMIX / IPPO / MAPPO.

All agents share parameters and receive a one-hot agent id. Environments are batched
torch tensors (E parallel copies) so that every step is a single tensor operation.
"""
import math, time, json, os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEV = torch.device("cpu")

# --------------------------------------------------------------------------------------
# Environments.  API: reset() -> obs [E,N,O], state [E,S]
#                step(a [E,N] long) -> obs, state, reward [E], done [E] (auto-reset)
# --------------------------------------------------------------------------------------
class MatrixGame:
    """One-step, two-agent cooperative matrix game (Claus & Boutilier, 1998)."""
    PAYOFFS = {
        "climbing": [[11, -30, 0], [-30, 7, 6], [0, 0, 5]],
        "penalty":  [[-100, 0, 10], [0, 2, 0], [10, 0, -100]],
    }
    def __init__(self, name, E, seed=0):
        self.P = torch.tensor(self.PAYOFFS[name], dtype=torch.float32)
        self.E, self.N, self.A, self.ep_len = E, 2, 3, 1
        self.obs_dim, self.state_dim = 1, 1
    def _obs(self):
        return torch.ones(self.E, self.N, 1), torch.ones(self.E, 1)
    def reset(self): return self._obs()
    def step(self, a):
        r = self.P[a[:, 0], a[:, 1]]
        o, s = self._obs()
        return o, s, r, torch.ones(self.E, dtype=torch.bool)


class Spread:
    """Cooperative navigation, re-implementing MPE simple_spread dynamics (Lowe et al., 2017):
    N agents must cover N landmarks; shared reward = -sum_l min_a dist(a, l) - collisions."""
    def __init__(self, E, N=3, ep_len=25, seed=0):
        self.E, self.N, self.L, self.A, self.ep_len = E, N, N, 5, ep_len
        self.g = torch.Generator().manual_seed(seed)
        self.size, self.dt, self.damp, self.accel = 0.15, 0.1, 0.25, 5.0
        self.obs_dim = 4 + 2 * self.L + 2 * (N - 1)
        self.state_dim = 4 * N + 2 * self.L
        self.dirs = torch.tensor([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]], dtype=torch.float32)
    def _rand(self, *shape): return torch.rand(*shape, generator=self.g) * 2 - 1
    def reset(self, mask=None):
        if mask is None: mask = torch.ones(self.E, dtype=torch.bool)
        if not hasattr(self, "pos"):
            self.pos = torch.zeros(self.E, self.N, 2); self.vel = torch.zeros(self.E, self.N, 2)
            self.lm = torch.zeros(self.E, self.L, 2); self.t = torch.zeros(self.E, dtype=torch.long)
        k = int(mask.sum())
        if k:
            self.pos[mask] = self._rand(k, self.N, 2); self.vel[mask] = 0
            self.lm[mask] = self._rand(k, self.L, 2) * 0.8; self.t[mask] = 0
        return self._obs()
    def _obs(self):
        rel_l = (self.lm[:, None, :, :] - self.pos[:, :, None, :]).reshape(self.E, self.N, -1)
        rel_o = self.pos[:, None, :, :] - self.pos[:, :, None, :]           # [E,N,N,2]
        eye = torch.eye(self.N, dtype=torch.bool)
        rel_o = rel_o[:, ~eye].reshape(self.E, self.N, (self.N - 1) * 2)
        obs = torch.cat([self.vel, self.pos, rel_l, rel_o], -1)
        state = torch.cat([self.pos.reshape(self.E, -1), self.vel.reshape(self.E, -1), self.lm.reshape(self.E, -1)], -1)
        return obs, state
    def step(self, a):
        u = self.dirs[a] * self.accel
        self.vel = self.vel * (1 - self.damp) + u * self.dt
        self.pos = self.pos + self.vel * self.dt
        d = torch.cdist(self.lm, self.pos)                                    # [E,L,N]
        r = -d.min(-1).values.sum(-1)
        dd = torch.cdist(self.pos, self.pos) + torch.eye(self.N) * 10
        r = r - ((dd < 2 * self.size).float().sum((1, 2)) / 2)
        self.t += 1
        done = self.t >= self.ep_len
        self.reset(done)                     # auto-reset finished copies
        o, s = self._obs()
        return o, s, r, done
    def coverage(self):
        """Mean min distance per landmark (lower is better) - a task-level metric."""
        return torch.cdist(self.lm, self.pos).min(-1).values.mean(-1)


class PredatorPrey:
    """Two predators on a G x G grid must both be adjacent to a randomly moving prey at the
    same step to capture it (+10, episode ends). If only one predator is adjacent, the team
    receives a mis-coordination penalty -p (relative-overgeneralisation variant, cf. Boehmer
    et al., 2020); -0.05 per step otherwise."""
    def __init__(self, E, G=10, ep_len=50, seed=0, p=1.0):
        self.E, self.N, self.A, self.G, self.ep_len, self.p = E, 2, 5, G, ep_len, p
        self.g = torch.Generator().manual_seed(seed)
        self.obs_dim, self.state_dim = 6, 6
        self.dirs = torch.tensor([[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]])
    def _ri(self, *shape): return torch.randint(0, self.G, shape, generator=self.g)
    def reset(self, mask=None):
        if mask is None: mask = torch.ones(self.E, dtype=torch.bool)
        if not hasattr(self, "pred"):
            self.pred = torch.zeros(self.E, 2, 2, dtype=torch.long); self.prey = torch.zeros(self.E, 2, dtype=torch.long)
            self.t = torch.zeros(self.E, dtype=torch.long)
        k = int(mask.sum())
        if k:
            self.pred[mask] = self._ri(k, 2, 2); self.prey[mask] = self._ri(k, 2); self.t[mask] = 0
        return self._obs()
    def _obs(self):
        G = self.G - 1
        own = self.pred.float() / G
        other = self.pred.flip(1).float() / G - own
        prey = self.prey[:, None, :].float() / G - own
        obs = torch.cat([own, other, prey], -1)
        state = torch.cat([self.pred.reshape(self.E, -1).float() / G, self.prey.float() / G], -1)
        return obs, state
    def step(self, a):
        self.pred = (self.pred + self.dirs[a]).clamp(0, self.G - 1)
        pm = torch.randint(0, 5, (self.E,), generator=self.g)
        self.prey = (self.prey + self.dirs[pm]).clamp(0, self.G - 1)
        adj = (self.pred - self.prey[:, None, :]).abs().sum(-1) <= 1         # [E,2]
        cap = adj.all(-1)
        one = adj.sum(-1) == 1
        r = torch.where(cap, torch.tensor(10.0), torch.where(one, torch.tensor(-self.p), torch.tensor(-0.05)))
        self.t += 1
        done = cap | (self.t >= self.ep_len)
        self.reset(done)
        o, s = self._obs()
        return o, s, r, done


def make_env(name, E, seed):
    if name in MatrixGame.PAYOFFS: return MatrixGame(name, E, seed)
    if name == "spread": return Spread(E, seed=seed)
    if name == "predprey_easy": return PredatorPrey(E, seed=seed, p=1.0)
    if name == "predprey_hard": return PredatorPrey(E, seed=seed, p=3.0)
    raise ValueError(name)

# --------------------------------------------------------------------------------------
# Networks
# --------------------------------------------------------------------------------------
def mlp(i, o, h=64): return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))

def with_id(obs):
    E, N, _ = obs.shape
    return torch.cat([obs, torch.eye(N).expand(E, N, N)], -1)

class QMixer(nn.Module):
    """Monotonic mixing network with hypernetworks (Rashid et al., 2018)."""
    def __init__(self, N, S, emb=32):
        super().__init__(); self.N, self.emb = N, emb
        self.hw1 = nn.Sequential(nn.Linear(S, 64), nn.ReLU(), nn.Linear(64, N * emb)); self.hb1 = nn.Linear(S, emb)
        self.hw2 = nn.Sequential(nn.Linear(S, 64), nn.ReLU(), nn.Linear(64, emb))
        self.hb2 = nn.Sequential(nn.Linear(S, emb), nn.ReLU(), nn.Linear(emb, 1))
    def forward(self, q, s):
        w1 = self.hw1(s).abs().view(-1, self.N, self.emb); b1 = self.hb1(s).view(-1, 1, self.emb)
        h = F.elu(torch.bmm(q.view(-1, 1, self.N), w1) + b1)
        w2 = self.hw2(s).abs().view(-1, self.emb, 1); b2 = self.hb2(s).view(-1, 1, 1)
        return (torch.bmm(h, w2) + b2).view(-1)

# --------------------------------------------------------------------------------------
# Evaluation (greedy / deterministic policy)
# --------------------------------------------------------------------------------------
@torch.no_grad()
def evaluate(env_name, act_fn, seed, episodes=32):
    env = make_env(env_name, episodes, seed + 10_000)
    obs, st = env.reset(); ret = torch.zeros(episodes); alive = torch.ones(episodes, dtype=torch.bool)
    extra = torch.zeros(episodes); caught = torch.zeros(episodes, dtype=torch.bool)
    for t in range(env.ep_len):
        a = act_fn(obs, st)
        if env_name == "spread" and t == env.ep_len - 1: extra = env.coverage().clone()
        obs, st, r, d = env.step(a)
        ret += r * alive.float(); caught |= alive & (r >= 10); alive &= ~d
        if not alive.any(): break
    out = {"return": ret.mean().item()}
    if env_name == "spread": out["final_landmark_dist"] = extra.mean().item()
    if env_name.startswith("predprey"): out["capture_rate"] = caught.float().mean().item()
    return out

# --------------------------------------------------------------------------------------
# Value-based learners: IQL, VDN, QMIX (shared Q-network, double-DQN targets)
# --------------------------------------------------------------------------------------
def train_value(env_name, algo, seed, total_steps, E=32, lr=5e-4, gamma=0.99, buf=100_000, batch=256,
                eps_anneal_frac=0.4, target_every=200, eval_every=10_000, log=None):
    torch.manual_seed(seed); np.random.seed(seed)
    env = make_env(env_name, E, seed); N, A = env.N, env.A
    q = mlp(env.obs_dim + N, A); qt = mlp(env.obs_dim + N, A); qt.load_state_dict(q.state_dict())
    mix = QMixer(N, env.state_dim) if algo == "qmix" else None
    mixt = QMixer(N, env.state_dim) if algo == "qmix" else None
    if mix is not None: mixt.load_state_dict(mix.state_dict())
    params = list(q.parameters()) + (list(mix.parameters()) if mix is not None else [])
    opt = torch.optim.Adam(params, lr=lr)
    B = {k: None for k in ("o", "s", "a", "r", "o2", "s2", "d")}; ptr, size = 0, 0
    def store(**kw):
        nonlocal ptr, size
        n = kw["r"].shape[0]
        for k, v in kw.items():
            if B[k] is None: B[k] = torch.zeros((buf,) + tuple(v.shape[1:]), dtype=v.dtype)
            idx = (torch.arange(n) + ptr) % buf; B[k][idx] = v
        ptr = (ptr + n) % buf; size = min(size + n, buf)
    obs, st = env.reset(); steps, upd, curve, t0 = 0, 0, [], time.time()
    act_greedy = lambda o, s: q(with_id(o)).argmax(-1)
    while steps < total_steps:
        eps = max(0.05, 1 - (1 - 0.05) * steps / (eps_anneal_frac * total_steps))
        with torch.no_grad():
            a = q(with_id(obs)).argmax(-1)
            rnd = torch.rand(E, N) < eps
            a = torch.where(rnd, torch.randint(0, A, (E, N)), a)
        o2, s2, r, d = env.step(a)
        # with auto-reset, o2 of a finished copy is the new episode's first obs; d masks bootstrapping
        store(o=obs, s=st, a=a, r=r, o2=o2, s2=s2, d=d.float())
        obs, st = o2, s2; steps += E
        if size >= batch:
            i = torch.randint(0, size, (batch,))
            ob, sb, ab, rb, o2b, s2b, db = (B[k][i] for k in ("o", "s", "a", "r", "o2", "s2", "d"))
            qs = q(with_id(ob)).gather(-1, ab[..., None]).squeeze(-1)                  # [b,N]
            with torch.no_grad():
                a2 = q(with_id(o2b)).argmax(-1, keepdim=True)
                qn = qt(with_id(o2b)).gather(-1, a2).squeeze(-1)
            if algo == "iql":
                y = rb[:, None] + gamma * (1 - db[:, None]) * qn; loss = F.mse_loss(qs, y)
            elif algo == "vdn":
                y = rb + gamma * (1 - db) * qn.sum(-1); loss = F.mse_loss(qs.sum(-1), y)
            else:
                with torch.no_grad(): y = rb + gamma * (1 - db) * mixt(qn, s2b)
                loss = F.mse_loss(mix(qs, sb), y)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(params, 10); opt.step(); upd += 1
            if upd % target_every == 0:
                qt.load_state_dict(q.state_dict())
                if mix is not None: mixt.load_state_dict(mix.state_dict())
        if steps % eval_every < E or steps >= total_steps:
            ev = evaluate(env_name, act_greedy, seed); ev.update(step=steps, wall_s=time.time() - t0); curve.append(ev)
            if log: log(f"{algo} {env_name} s{seed} {steps} {ev}")
    return curve, act_greedy

# --------------------------------------------------------------------------------------
# Policy-gradient learners: IPPO (local critic) and MAPPO (centralised critic)
# --------------------------------------------------------------------------------------
def train_ppo(env_name, algo, seed, total_steps, E=32, T=None, lr=7e-4, gamma=0.99, lam=0.95, clip=0.2,
              epochs=10, minibatches=4, ent=0.01, eval_every=10_000, log=None):
    torch.manual_seed(seed); np.random.seed(seed)
    env = make_env(env_name, E, seed); N, A = env.N, env.A
    T = T or max(env.ep_len, 25)
    actor = mlp(env.obs_dim + N, A)
    cin = (env.state_dim + N) if algo == "mappo" else (env.obs_dim + N)
    critic = mlp(cin, 1)
    opt = torch.optim.Adam(list(actor.parameters()) + list(critic.parameters()), lr=lr, eps=1e-5)
    def cval(o, s):
        if algo == "mappo":
            E_, N_ = o.shape[:2]
            x = torch.cat([s[:, None, :].expand(E_, N_, s.shape[-1]), torch.eye(N_).expand(E_, N_, N_)], -1)
        else: x = with_id(o)
        return critic(x).squeeze(-1)
    obs, st = env.reset(); steps, curve, t0 = 0, [], time.time()
    act_greedy = lambda o, s: actor(with_id(o)).argmax(-1)
    while steps < total_steps:
        O, S, Acts, LP, R, D, V = [], [], [], [], [], [], []
        with torch.no_grad():
            for _ in range(T):
                logits = actor(with_id(obs)); dist = torch.distributions.Categorical(logits=logits)
                a = dist.sample(); v = cval(obs, st)
                o2, s2, r, d = env.step(a)
                O.append(obs); S.append(st); Acts.append(a); LP.append(dist.log_prob(a)); R.append(r); D.append(d.float()); V.append(v)
                obs, st = o2, s2; steps += E
            vlast = cval(obs, st)
        R = torch.stack(R); D = torch.stack(D); V = torch.stack(V)                    # [T,E], [T,E,N]
        adv = torch.zeros_like(V); gae = torch.zeros(E, N)
        for t in reversed(range(T)):
            vn = vlast if t == T - 1 else V[t + 1]
            delta = R[t][:, None] + gamma * vn * (1 - D[t][:, None]) - V[t]
            gae = delta + gamma * lam * (1 - D[t][:, None]) * gae; adv[t] = gae
        ret = adv + V
        O = torch.stack(O).reshape(T * E, N, -1); S = torch.stack(S).reshape(T * E, -1)
        Acts = torch.stack(Acts).reshape(T * E, N); LP = torch.stack(LP).reshape(T * E, N)
        adv = adv.reshape(T * E, N); ret = ret.reshape(T * E, N)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        n = T * E; mb = n // minibatches
        for _ in range(epochs):
            perm = torch.randperm(n)
            for k in range(minibatches):
                i = perm[k * mb:(k + 1) * mb]
                dist = torch.distributions.Categorical(logits=actor(with_id(O[i])))
                ratio = (dist.log_prob(Acts[i]) - LP[i]).exp()
                pl = -torch.min(ratio * adv[i], ratio.clamp(1 - clip, 1 + clip) * adv[i]).mean()
                vl = F.mse_loss(cval(O[i], S[i]), ret[i])
                loss = pl + 0.5 * vl - ent * dist.entropy().mean()
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(list(actor.parameters()) + list(critic.parameters()), 10); opt.step()
        if steps % eval_every < T * E or steps >= total_steps:
            ev = evaluate(env_name, act_greedy, seed); ev.update(step=steps, wall_s=time.time() - t0); curve.append(ev)
            if log: log(f"{algo} {env_name} s{seed} {steps} {ev}")
    return curve, act_greedy


def run(env_name, algo, seed, total_steps, **kw):
    if algo in ("iql", "vdn", "qmix"): return train_value(env_name, algo, seed, total_steps, **kw)
    return train_ppo(env_name, algo, seed, total_steps, **kw)
