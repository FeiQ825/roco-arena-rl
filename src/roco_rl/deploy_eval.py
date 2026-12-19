"""Deployment-style benchmark for ranked PVP (mode 5001).

Differs from the mirror-team league: the player always uses the selected team
(``models/team_best.json`` by default), while opponent teams are drawn from the
env's random team pool each episode — closer to a real ladder with varied
opponents.  Opponents: rule / random / mixture (random+rule+policy pool) /
policy (the policy pool as an ensemble opponent).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .benchmark import run_eval
from .policy import load_policy

DEFAULT_CONFIGS = {
    "mixed_v2": "models/roco_policy_mixed_v2_best.npz",
    "ens4_v2_rand_best_team": (
        "models/roco_policy_mixed_v2_best.npz,models/roco_policy_randteam_best.npz,"
        "models/roco_policy_best.npz,models/roco_policy_team_best.npz"
    ),
    "ens2_best_selfplay": "models/roco_policy_best.npz,models/roco_policy_selfplay.npz",
    "best": "models/roco_policy_best.npz",
}
DEFAULT_POOL = (
    "models/roco_policy_best.npz,models/roco_policy_selfplay.npz,"
    "models/roco_policy_team_best.npz,models/roco_policy_randteam_best.npz"
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Deployment benchmark (fixed team, varied opponents)")
    ap.add_argument("--configs", default=None,
                    help="optional JSON file mapping name -> policy spec; defaults to built-in configs")
    ap.add_argument("--opponents", default="rule,random,mixture,policy")
    ap.add_argument("--seeds", default="2026,777")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--team-file", default="models/team_best.json")
    ap.add_argument("--pool", default=DEFAULT_POOL)
    ap.add_argument("--team-pool-size", type=int, default=32)
    ap.add_argument("--search-mode", default=None,
                    help="optional search mode for the player (e.g. expectimax)")
    ap.add_argument("--db-path", default=None)
    ap.add_argument("--out", default="models/deployment_eval_report.json")
    args = ap.parse_args(argv)

    from .env import RocoArenaEnv

    configs = DEFAULT_CONFIGS
    if args.configs:
        configs = json.loads(Path(args.configs).read_text(encoding="utf-8"))
    seeds = [int(s) for s in str(args.seeds).split(",") if s.strip()]
    opponents = [s.strip() for s in str(args.opponents).split(",") if s.strip()]
    env = RocoArenaEnv(
        opponent="rule", opponent_policy=args.pool, seed=seeds[0],
        team_pool_size=args.team_pool_size, db_path=args.db_path,
        reward_mode="sparse",
    )
    results = {}
    try:
        for name, spec in configs.items():
            pol = load_policy(spec)
            row = {}
            for opp in opponents:
                for seed in seeds:
                    r = run_eval(env, pol, opponent=opp, episodes=args.episodes,
                                 seed=seed, team_file=args.team_file,
                                 search_mode=args.search_mode)
                    row[f"{opp}@{seed}"] = r["win_rate"]
            results[name] = row
            print(name, row)
    finally:
        env.close()
    doc = {
        "mode": "ranked-5001",
        "protocol": ("player uses fixed team file; opponent team drawn from env random "
                     f"team pool (size {args.team_pool_size}); {args.episodes} episodes per cell"),
        "team_file": args.team_file,
        "search_mode": args.search_mode,
        "opponent_pool": args.pool,
        "opponents": opponents,
        "seeds": seeds,
        "models": configs,
        "results": results,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
