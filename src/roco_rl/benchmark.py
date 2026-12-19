"""Reproducible ranked-PVP benchmark report for a NumPy policy + team."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .features import encode_observation
from .policy import load_policy


def run_eval(env, policy, *, opponent: str, episodes: int, seed: int,
             search_mode: str | None = None, team_file: str | None = None,
             value_model: str | None = None) -> dict:
    import random
    from .search import search_action

    value_net = None
    if value_model:
        from .value import NumpyValueNet
        value_net = NumpyValueNet.load(value_model)
    fixed_team = None
    if team_file:
        doc = json.loads(Path(team_file).read_text(encoding="utf-8"))
        fixed_team = (doc.get("best") or {}).get("team") or doc.get("team")
    env.opponent_name = opponent
    wins = {"player": 0, "opponent": 0, "none": 0}
    turns: list[int] = []
    for i in range(int(episodes)):
        ep_seed = int(seed) * 100003 + i
        env.reset(seed=ep_seed,
                  options={"team_a": fixed_team} if fixed_team else None)
        rng = random.Random(ep_seed)
        while True:
            raw = env.raw_observation()
            if raw is None:
                break
            mask = env.current_action_mask
            if not mask.any():
                idx = 0
            elif search_mode is not None:
                idx = search_action(env, policy, seed=ep_seed, mode=search_mode,
                                    value_net=value_net)
            else:
                idx = policy.act(encode_observation(raw, env.data), mask,
                                 deterministic=True, rng=rng)
            _, _, terminated, truncated, info = env.step(int(idx))
            if terminated or truncated:
                w = info.get("winner") or "none"
                wins[w] = wins.get(w, 0) + 1
                turns.append(int(info.get("turn") or 0))
                break
    total = sum(wins.values())
    return {
        "opponent": opponent,
        "episodes": total,
        "wins": wins,
        "win_rate": round(wins.get("player", 0) / total, 4) if total else 0.0,
        "avg_turns": round(float(np.mean(turns)), 2) if turns else 0.0,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Benchmark a ranked PVP policy")
    ap.add_argument("--model", default="models/roco_policy_team_best.npz")
    ap.add_argument("--team-file", default="models/team_best.json")
    ap.add_argument("--opponents", default="random,rule")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--search-mode",
                    choices=["none", "greedy", "minimax", "expectimax",
                             "minimax2", "expectimax2"],
                    default="none")
    ap.add_argument("--value-model", default=None,
                    help="optional NumpyValueNet .npz for search leaf evaluation")
    ap.add_argument("--db-path", default=None)
    ap.add_argument("--team-pool-size", type=int, default=32)
    ap.add_argument("--out", default="models/evaluation_report.json")
    args = ap.parse_args(argv)

    from .env import RocoArenaEnv
    policy = load_policy(args.model)
    env = RocoArenaEnv(
        opponent="rule", seed=args.seed, team_pool_size=args.team_pool_size,
        db_path=args.db_path, reward_mode="sparse",
    )
    results = []
    try:
        for opp in [x.strip() for x in args.opponents.split(",") if x.strip()]:
            r = run_eval(env, policy, opponent=opp, episodes=args.episodes,
                         seed=args.seed, search_mode=(
                             None if args.search_mode == "none" else args.search_mode),
                         team_file=args.team_file,
                         value_model=args.value_model)
            results.append(r)
            print(f"{opp}: {r['wins']['player']}/{r['episodes']} "
                  f"({r['win_rate']:.2%})")
    finally:
        env.close()
    doc = {
        "model": args.model,
        "team_file": args.team_file,
        "mode": "ranked-5001",
        "seed": args.seed,
        "episodes_per_opponent": args.episodes,
        "search_mode": args.search_mode,
        "results": results,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
