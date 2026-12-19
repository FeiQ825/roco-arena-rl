"""Evaluate a NumpyMLPPolicy on ranked PVP (mode 5001)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .features import encode_observation
from .policy import NumpyMLPPolicy


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate ranked-PVP policy")
    ap.add_argument("--model", required=True)
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--opponent", choices=["random", "rule"], default="random")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--team-pool-size", type=int, default=32)
    ap.add_argument("--db-path", default=None)
    ap.add_argument("--stochastic", action="store_true")
    args = ap.parse_args(argv)

    from .env import RocoArenaEnv
    policy = NumpyMLPPolicy.load(Path(args.model))
    env = RocoArenaEnv(
        opponent=args.opponent, seed=args.seed,
        team_pool_size=args.team_pool_size, db_path=args.db_path,
        reward_mode="sparse",
    )
    wins = {"player": 0, "opponent": 0, "none": 0}
    turns: list[int] = []
    try:
        import random
        for i in range(int(args.episodes)):
            env.reset(seed=args.seed * 100003 + i)
            ep_rng = random.Random(args.seed * 100003 + i)
            while True:
                raw = env.raw_observation()
                if raw is None:
                    break
                vec = encode_observation(raw, env.data)
                mask = env.current_action_mask
                if not mask.any():
                    idx = 0
                else:
                    idx = policy.act(vec, mask, deterministic=not args.stochastic,
                                     rng=ep_rng)
                _, _, terminated, truncated, info = env.step(int(idx))
                if terminated or truncated:
                    w = info.get("winner") or "none"
                    wins[w] = wins.get(w, 0) + 1
                    turns.append(int(info.get("turn") or 0))
                    break
    finally:
        env.close()
    total = sum(wins.values())
    win_rate = wins.get("player", 0) / total if total else 0.0
    print(json.dumps({
        "model": args.model,
        "mode": "ranked-5001",
        "opponent": args.opponent,
        "episodes": total,
        "wins": wins,
        "win_rate": round(win_rate, 4),
        "avg_turns": round(float(np.mean(turns)), 2) if turns else 0.0,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
