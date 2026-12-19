"""Train a NumPy value net (P(player wins | visible obs)) for search leaves.

Data collection runs the given policy against a mixture of opponents (rule /
random / policy pool) and labels every player decision state with the episode
outcome (win=1, draw=0.5, loss=0).  The trained net is used by
``roco_rl.search.search_action(..., value_net=...)`` at search leaves.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .features import encode_observation
from .policy import load_policy


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x))


class _Adam:
    def __init__(self, params: list[np.ndarray], lr: float = 1e-3,
                 beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.params = params
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]

    def step(self, grads: list[np.ndarray]) -> None:
        self.t += 1
        bc1 = 1.0 - self.beta1 ** self.t
        bc2 = 1.0 - self.beta2 ** self.t
        for i, (p, g) in enumerate(zip(self.params, grads)):
            g = np.clip(g, -10.0, 10.0)
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * (g * g)
            mhat = self.m[i] / bc1
            vhat = self.v[i] / bc2
            p -= self.lr * mhat / (np.sqrt(vhat) + self.eps)


def collect_value_data(env, policy, *, episodes: int, seed: int,
                       opponent_specs: list[tuple[str, str | None]],
                       fixed_team: dict | None = None,
                       max_samples: int = 60000):
    """Collect (obs_vec, outcome) pairs from player decision states."""
    if not opponent_specs:
        opponent_specs = [("rule", None)]
    X: list[np.ndarray] = []
    Y: list[float] = []
    for i in range(int(episodes)):
        kind, path = opponent_specs[i % len(opponent_specs)]
        env.opponent_name = str(kind)
        if kind == "policy":
            env.opponent_policy_paths = [Path(path)]
            env.opponent_policy_path = Path(path)
        ep_seed = int(seed) * 100003 + i
        env.reset(seed=ep_seed,
                  options={"team_a": fixed_team} if fixed_team else None)
        vecs: list[np.ndarray] = []
        y = 0.5
        while True:
            raw = env.raw_observation()
            mask = env.current_action_mask
            if raw is None or not mask.any():
                break
            vec = encode_observation(raw, env.data).astype(np.float32)
            vecs.append(vec)
            idx = policy.act(vec, mask, deterministic=True)
            _, _, terminated, truncated, info = env.step(int(idx))
            if terminated or truncated:
                w = info.get("winner")
                y = 1.0 if w == "player" else (0.0 if w == "opponent" else 0.5)
                break
        for v in vecs:
            X.append(v)
            Y.append(y)
        if len(X) >= max_samples:
            break
    if not X:
        raise RuntimeError("value collection produced no samples")
    return np.stack(X), np.asarray(Y, dtype=np.float32)


def train_value_net(X: np.ndarray, Y: np.ndarray, *, epochs: int = 40,
                    hidden: tuple[int, int] = (128, 64), lr: float = 1e-3,
                    seed: int = 0, batch_size: int = 256):
    """Train the value MLP with BCE; return (NumpyValueNet, metrics dict)."""
    from .value import NumpyValueNet

    rng = np.random.default_rng(seed)
    n = len(X)
    perm = rng.permutation(n)
    n_val = max(1, int(n * 0.15)) if n > 4 else 0
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:] if n_val else perm
    Xtr, Ytr = X[tr_idx], Y[tr_idx]
    Xval, Yval = (X[val_idx], Y[val_idx]) if n_val else (X[:0], Y[:0])
    mean = Xtr.mean(axis=0).astype(np.float32)
    std = Xtr.std(axis=0).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)

    def norm(a):
        return ((a - mean) / std).astype(np.float32)

    Xtr_n, Xval_n = norm(Xtr), norm(Xval)
    d = int(X.shape[1])
    h1, h2 = int(hidden[0]), int(hidden[1])
    r = np.random.default_rng(seed + 1)

    def init(shape, scale=None):
        scale = scale if scale is not None else float(np.sqrt(1.0 / shape[0]))
        return (r.standard_normal(shape) * scale).astype(np.float32)

    params = [
        init((d, h1)), np.zeros(h1, dtype=np.float32),
        init((h1, h2)), np.zeros(h2, dtype=np.float32),
        init((h2, 1)), np.zeros(1, dtype=np.float32),
    ]
    adam = _Adam(params, lr=float(lr))
    bs = max(1, min(int(batch_size), len(Xtr_n)))
    for _epoch in range(int(epochs)):
        order = r.permutation(len(Xtr_n))
        for start in range(0, len(Xtr_n), bs):
            idx = order[start:start + bs]
            x = Xtr_n[idx]
            y = Ytr[idx][:, None]
            m = len(x)
            w1, b1, w2, b2, w3, b3 = params
            z1 = x @ w1 + b1
            a1 = np.tanh(z1)
            z2 = a1 @ w2 + b2
            a2 = np.tanh(z2)
            logit = a2 @ w3 + b3
            p = _sigmoid(logit)
            dlogit = (p - y) / m
            gw3 = a2.T @ dlogit
            gb3 = dlogit.sum(axis=0)
            da2 = dlogit @ w3.T
            dz2 = da2 * (1.0 - a2 * a2)
            gw2 = a1.T @ dz2
            gb2 = dz2.sum(axis=0)
            da1 = dz2 @ w2.T
            dz1 = da1 * (1.0 - a1 * a1)
            gw1 = x.T @ dz1
            gb1 = dz1.sum(axis=0)
            adam.step([gw1, gb1, gw2, gb2, gw3, gb3])

    def metrics(A, Yb):
        if len(A) == 0:
            return {"samples": 0}
        w1, b1, w2, b2, w3, b3 = params
        a1 = np.tanh(A @ w1 + b1)
        a2 = np.tanh(a1 @ w2 + b2)
        p = _sigmoid(a2 @ w3 + b3).reshape(-1)
        p = np.clip(p, 1e-6, 1 - 1e-6)
        bce = float(-np.mean(Yb * np.log(p) + (1 - Yb) * np.log(1 - p)))
        brier = float(np.mean((p - Yb) ** 2))
        acc = float(np.mean((p > 0.5) == (Yb > 0.5)))
        base_brier = float(np.mean((Yb.mean() - Yb) ** 2))
        return {"samples": int(len(A)), "bce": round(bce, 4),
                "brier": round(brier, 4), "base_brier": round(base_brier, 4),
                "acc": round(acc, 4), "mean_p": round(float(p.mean()), 4),
                "mean_y": round(float(Yb.mean()), 4)}

    net = NumpyValueNet(params[0], params[1], params[2], params[3],
                        params[4], params[5], obs_mean=mean, obs_std=std)
    stats = {"train": metrics(Xtr_n, Ytr), "val": metrics(Xval_n, Yval)}
    return net, stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train a value net for search leaves")
    ap.add_argument("--model", required=True,
                    help="player policy spec (comma-separated ensemble allowed)")
    ap.add_argument("--episodes", type=int, default=800)
    ap.add_argument("--seed", type=int, default=9090)
    ap.add_argument("--opponent", choices=["mixture", "policy", "rule", "random"],
                    default="mixture")
    ap.add_argument("--opponent-policy", default=None,
                    help="comma-separated policy pool for mixture/policy opponents")
    ap.add_argument("--team-file", default=None,
                    help="optional fixed team file (default: random team pool)")
    ap.add_argument("--team-pool-size", type=int, default=32)
    ap.add_argument("--max-samples", type=int, default=60000)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--hidden", type=int, nargs=2, default=(128, 64))
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--db-path", default=None)
    ap.add_argument("--out", default="models/roco_value_v1.npz")
    args = ap.parse_args(argv)

    from .env import RocoArenaEnv
    from .league import load_team

    pool = [p.strip() for p in str(args.opponent_policy or "").split(",") if p.strip()]
    pool = [p for p in pool if Path(p).exists()]
    if args.opponent == "mixture":
        specs: list[tuple[str, str | None]] = [("rule", None), ("random", None)]
        specs += [("policy", p) for p in pool]
    elif args.opponent == "policy":
        specs = [("policy", p) for p in pool] or [("rule", None)]
    elif args.opponent == "random":
        specs = [("random", None)]
    else:
        specs = [("rule", None)]

    policy = load_policy(args.model)
    team = load_team(args.team_file) if args.team_file else None
    env = RocoArenaEnv(
        opponent=specs[0][0], opponent_policy=(pool[0] if pool else None),
        seed=args.seed, team_pool_size=args.team_pool_size,
        db_path=args.db_path, reward_mode="sparse",
        fixed_team_a=team,
    )
    t0 = time.time()
    try:
        X, Y = collect_value_data(
            env, policy, episodes=args.episodes, seed=args.seed,
            opponent_specs=specs, fixed_team=team,
            max_samples=args.max_samples,
        )
    finally:
        env.close()
    print(f"collected {len(X)} samples in {time.time() - t0:.1f}s "
          f"(win rate {float(Y.mean()):.3f})")
    net, stats = train_value_net(
        X, Y, epochs=args.epochs, hidden=tuple(args.hidden),
        lr=args.lr, seed=args.seed,
    )
    print(json.dumps(stats, ensure_ascii=False))
    out = Path(args.out)
    net.save(out, extra={
        "mode": "ranked-5001", "samples": int(len(X)),
        "player_model": args.model, "opponent": args.opponent,
        "stats": stats, "seed": args.seed,
    })
    print(f"saved {out}")
    json_out = out.with_suffix(".json")
    json_out.write_text(json.dumps({
        "model": str(out), "mode": "ranked-5001",
        "player_model": args.model, "opponent": args.opponent,
        "opponent_policy": pool, "team_file": args.team_file,
        "episodes": args.episodes, "samples": int(len(X)),
        "epochs": args.epochs, "hidden": list(args.hidden),
        "seed": args.seed, "stats": stats,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
