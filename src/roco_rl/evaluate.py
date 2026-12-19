"""Evaluate a NumpyMLPPolicy on ranked PVP (mode 5001)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .features import encode_observation
from .policy import load_policy


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate ranked-PVP policy")
    ap.add_argument("--model", required=True)
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--opponent", choices=["random", "rule", "policy", "mixture"], default="random")
    ap.add_argument("--opponent-policy", default=None)
    ap.add_argument("--team-file", default=None)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--team-pool-size", type=int, default=32)
    ap.add_argument("--db-path", default=None)
    ap.add_argument("--stochastic", action="store_true")
    ap.add_argument("--search", action="store_true",
                    help="lookahead for NumPy policy")
    ap.add_argument("--search-mode",
                    choices=["greedy", "minimax", "expectimax",
                             "minimax2", "expectimax2"],
                    default="greedy")
    ap.add_argument("--value-model", default=None,
                    help="optional NumpyValueNet .npz for search leaf evaluation")
    args = ap.parse_args(argv)

    from .env import RocoArenaEnv
    model_path = Path(args.model)
    is_sb3 = model_path.suffix == ".zip"
    policy = None
    sb3_model = None
    value_net = None
    if args.value_model:
        from .value import NumpyValueNet
        value_net = NumpyValueNet.load(args.value_model)
    if is_sb3:
        from sb3_contrib import MaskablePPO
        sb3_model = MaskablePPO.load(str(model_path), device="cpu")
    else:
        policy = load_policy(model_path)
    env = RocoArenaEnv(
        opponent=args.opponent, seed=args.seed,
        team_pool_size=args.team_pool_size, db_path=args.db_path,
        reward_mode="sparse", opponent_policy=args.opponent_policy,
    )
    fixed_team = None
    if args.team_file:
        team_doc = json.loads(Path(args.team_file).read_text(encoding="utf-8"))
        fixed_team = (team_doc.get("best") or {}).get("team") or team_doc.get("team")
    wins = {"player": 0, "opponent": 0, "none": 0}
    turns: list[int] = []
    try:
        import random
        for i in range(int(args.episodes)):
            env.reset(seed=args.seed * 100003 + i,
                      options={"team_a": fixed_team} if fixed_team else None)
            ep_rng = random.Random(args.seed * 100003 + i)
            while True:
                raw = env.raw_observation()
                if raw is None:
                    break
                vec = encode_observation(raw, env.data)
                mask = env.current_action_mask
                if not mask.any():
                    idx = 0
                elif is_sb3:
                    idx, _ = sb3_model.predict(
                        vec, action_masks=mask,
                        deterministic=not args.stochastic)
                    idx = int(idx)
                elif args.search:
                    from .search import search_action
                    idx = search_action(env, policy, seed=args.seed * 100003 + i,
                                        mode=args.search_mode,
                                        value_net=value_net)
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
        "model_type": "maskable_ppo" if is_sb3 else "numpy_mlp",
        "mode": "ranked-5001",
        "opponent": args.opponent,
        "team_file": args.team_file,
        "episodes": total,
        "wins": wins,
        "win_rate": round(win_rate, 4),
        "avg_turns": round(float(np.mean(turns)), 2) if turns else 0.0,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
