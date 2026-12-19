"""Behavior-cloning trainer for ranked PVP (mode 5001).

Collects state/action pairs by letting RuleAgent play against RuleAgent/RandomAgent
inside ``RocoArenaEnv`` and trains the lightweight NumPy MLP policy. The result is
a deployable ``.npz`` model loadable by ``roco_rl.policy.PolicyAgent``.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np

from .features import ACTION_DIM, OBS_DIM, action_mask_and_map, encode_observation
from .policy import NumpyMLPPolicy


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


def _forward_cache(x: np.ndarray, m: np.ndarray,
                   params: tuple[np.ndarray, ...]):
    w1, b1, w2, b2, w3, b3 = params
    z1 = x @ w1 + b1
    a1 = np.maximum(z1, 0.0)
    z2 = a1 @ w2 + b2
    a2 = np.maximum(z2, 0.0)
    logits = a2 @ w3 + b3
    masked = np.where(m, logits, -1e9)
    mx = masked.max(axis=1, keepdims=True)
    ex = np.exp(masked - mx) * m
    s = np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)
    probs = ex / s
    return z1, a1, z2, a2, probs


def _batch_loss_acc(x: np.ndarray, m: np.ndarray, y: np.ndarray,
                    params: tuple[np.ndarray, ...]) -> tuple[float, float]:
    _, _, _, _, probs = _forward_cache(x, m, params)
    rows = np.arange(len(y))
    loss = float(-np.mean(np.log(np.maximum(probs[rows, y], 1e-12))))
    pred = np.argmax(np.where(m, probs, -1.0), axis=1)
    acc = float(np.mean(pred == y))
    return loss, acc


def _collect_dataset(env, *, episodes: int, seed: int, max_samples: int = 50000):
    from roco_arena.agents.base import AgentContext
    from roco_arena.agents.rule_agent import RuleAgent
    from roco_arena.config import ROOT as ROCO_ROOT

    X: list[np.ndarray] = []
    M: list[np.ndarray] = []
    Y: list[int] = []
    rng = random.Random(seed)
    for ep in range(int(episodes)):
        env.opponent_name = "rule" if ep % 2 == 0 else "random"
        ep_seed = int(seed) * 100003 + ep
        obs_vec, info = env.reset(seed=ep_seed)
        expert = RuleAgent("player", seed=ep_seed,
                           weights_path=ROCO_ROOT / "configs" / "rules.yaml")
        steps = 0
        while True:
            raw = env.raw_observation()
            if raw is None:
                break
            mask = env.current_action_mask
            legal = list(raw.legal_actions or [])
            if not legal or not mask.any():
                break
            ctx = AgentContext(seed=ep_seed,
                               tools={"engine": env.engine, "data": env.data})
            try:
                dec = expert.decide(raw, ctx)
                idx = env.index_for_action(dec.action)
            except Exception:
                idx = None
            if idx is None:
                valid = np.flatnonzero(mask)
                idx = int(rng.choice(valid.tolist()))
            vec = encode_observation(raw, env.data)
            X.append(vec.astype(np.float32))
            M.append(mask.astype(bool))
            Y.append(int(idx))
            obs_vec, reward, terminated, truncated, info = env.step(int(idx))
            steps += 1
            if terminated or truncated:
                break
            if len(X) >= max_samples:
                break
        if len(X) >= max_samples:
            break
    if not X:
        raise RuntimeError("collection produced no samples")
    return (np.stack(X), np.stack(M), np.asarray(Y, dtype=np.int64))


def _init_params(rng: np.random.Generator, hidden: tuple[int, int]):
    dims = [OBS_DIM, int(hidden[0]), int(hidden[1]), ACTION_DIM]
    w1 = (rng.standard_normal((dims[0], dims[1])) * np.sqrt(2.0 / dims[0])).astype(np.float32)
    b1 = np.zeros(dims[1], dtype=np.float32)
    w2 = (rng.standard_normal((dims[1], dims[2])) * np.sqrt(2.0 / dims[1])).astype(np.float32)
    b2 = np.zeros(dims[2], dtype=np.float32)
    w3 = (rng.standard_normal((dims[2], dims[3])) * np.sqrt(2.0 / dims[2])).astype(np.float32)
    b3 = np.zeros(dims[3], dtype=np.float32)
    return [w1, b1, w2, b2, w3, b3]


def train_from_arrays(
    X: np.ndarray,
    M: np.ndarray,
    Y: np.ndarray,
    *,
    seed: int = 0,
    epochs: int = 25,
    batch_size: int = 128,
    lr: float = 1e-3,
    hidden: tuple[int, int] = (128, 64),
    val_ratio: float = 0.1,
):
    rng = np.random.default_rng(seed)
    valid_rows = M[np.arange(len(Y)), Y]
    X, M, Y = X[valid_rows], M[valid_rows], Y[valid_rows]
    n = len(Y)
    if n == 0:
        raise RuntimeError("no valid samples after mask filtering")
    order = rng.permutation(n)
    n_val = max(1, int(round(n * val_ratio))) if n > 10 else 0
    val_idx, train_idx = order[:n_val], order[n_val:] if n_val else order
    X_tr, M_tr, Y_tr = X[train_idx], M[train_idx], Y[train_idx]
    X_va, M_va, Y_va = X[val_idx], M[val_idx], Y[val_idx]
    mean = X_tr.mean(axis=0).astype(np.float32)
    std = X_tr.std(axis=0).astype(np.float32)
    std = np.where(std < 1e-3, 1.0, std).astype(np.float32)

    params = _init_params(rng, hidden)
    opt = _Adam(params, lr=lr)
    for epoch in range(max(1, int(epochs))):
        perm = rng.permutation(len(Y_tr))
        total_loss = 0.0
        total_acc = 0.0
        batches = 0
        for start in range(0, len(perm), int(batch_size)):
            b = perm[start:start + int(batch_size)]
            xb = (X_tr[b] - mean) / std
            mb = M_tr[b]
            yb = Y_tr[b]
            w1, b1, w2, b2, w3, b3 = params
            z1, a1, z2, a2, probs = _forward_cache(xb, mb, params)
            rows = np.arange(len(yb))
            loss = float(-np.mean(np.log(np.maximum(probs[rows, yb], 1e-12))))
            dlogits = probs.copy()
            dlogits[rows, yb] -= 1.0
            dlogits = (dlogits / max(1, len(yb))) * mb
            gw3 = a2.T @ dlogits
            gb3 = dlogits.sum(axis=0)
            da2 = dlogits @ w3.T
            dz2 = da2 * (z2 > 0)
            gw2 = a1.T @ dz2
            gb2 = dz2.sum(axis=0)
            da1 = dz2 @ w2.T
            dz1 = da1 * (z1 > 0)
            gw1 = xb.T @ dz1
            gb1 = dz1.sum(axis=0)
            opt.step([gw1.astype(np.float32), gb1.astype(np.float32),
                      gw2.astype(np.float32), gb2.astype(np.float32),
                      gw3.astype(np.float32), gb3.astype(np.float32)])
            total_loss += loss * len(yb)
            pred = np.argmax(np.where(mb, probs, -1.0), axis=1)
            total_acc += float(np.mean(pred == yb)) * len(yb)
            batches += 1
        train_loss = total_loss / max(1, len(Y_tr))
        train_acc = total_acc / max(1, len(Y_tr))
        msg = f"epoch {epoch + 1}/{epochs} loss={train_loss:.4f} acc={train_acc:.4f}"
        if n_val:
            xv = (X_va - mean) / std
            vloss, vacc = _batch_loss_acc(xv, M_va, Y_va, params)
            msg += f" val_loss={vloss:.4f} val_acc={vacc:.4f}"
        print(msg)

    w1, b1, w2, b2, w3, b3 = params
    policy = NumpyMLPPolicy(
        w1=w1, b1=b1, w2=w2, b2=b2, w3=w3, b3=b3,
        obs_mean=mean, obs_std=std,
        metadata={
            "schema_version": 1,
            "mode": "ranked-5001",
            "obs_dim": OBS_DIM,
            "action_dim": ACTION_DIM,
            "hidden": [int(hidden[0]), int(hidden[1])],
            "samples": int(n),
            "train_accuracy": float(train_acc),
            "val_accuracy": float(vacc) if n_val else None,
        },
    )
    return policy, {
        "samples": int(n),
        "train_accuracy": float(train_acc),
        "val_accuracy": float(vacc) if n_val else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Train ranked-PVP BC policy")
    ap.add_argument("--episodes", type=int, default=120)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, nargs=2, default=(128, 64))
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--team-pool-size", type=int, default=32)
    ap.add_argument("--db-path", default=None)
    ap.add_argument("--out", default="models/roco_policy_v1.npz")
    args = ap.parse_args()

    from .env import RocoArenaEnv
    env = RocoArenaEnv(
        opponent="rule", seed=args.seed,
        team_pool_size=args.team_pool_size,
        db_path=args.db_path, reward_mode="sparse",
    )
    try:
        X, M, Y = _collect_dataset(env, episodes=args.episodes, seed=args.seed)
    finally:
        env.close()
    print(f"collected {len(Y)} decisions from {args.episodes} episodes")
    policy, metrics = train_from_arrays(
        X, M, Y, seed=args.seed, epochs=args.epochs,
        batch_size=args.batch_size, lr=args.lr,
        hidden=(int(args.hidden[0]), int(args.hidden[1])),
    )
    out = Path(args.out)
    policy.save(out, extra={
        "episodes": int(args.episodes),
        "seed": int(args.seed),
        "train_accuracy": metrics["train_accuracy"],
        "val_accuracy": metrics["val_accuracy"],
    })
    meta_path = out.with_suffix(".json")
    meta_path.write_text(json.dumps({
        "model": str(out),
        "mode": "ranked-5001",
        "obs_dim": OBS_DIM,
        "action_dim": ACTION_DIM,
        "episodes": int(args.episodes),
        "samples": metrics["samples"],
        "train_accuracy": metrics["train_accuracy"],
        "val_accuracy": metrics["val_accuracy"],
        "hidden": [int(args.hidden[0]), int(args.hidden[1])],
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"saved {out} ({out.stat().st_size} bytes)")
    print(json.dumps(metrics, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
