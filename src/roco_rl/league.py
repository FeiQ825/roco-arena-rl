"""Round-robin Elo evaluation for ranked-PVP NumPy policies."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .features import encode_observation
from .policy import NumpyMLPPolicy


def _play(env, policy, *, episodes: int, seed: int) -> tuple[int, int]:
    wins = 0
    games = 0
    for i in range(int(episodes)):
        ep_seed = int(seed) * 100003 + i
        env.reset(seed=ep_seed)
        while True:
            raw = env.raw_observation()
            if raw is None:
                break
            mask = env.current_action_mask
            if not mask.any():
                idx = 0
            else:
                idx = policy.act(encode_observation(raw, env.data), mask,
                                 deterministic=True)
            _, _, terminated, truncated, info = env.step(int(idx))
            if terminated or truncated:
                games += 1
                wins += int((info.get("winner") or "none") == "player")
                break
    return wins, games


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Round-robin Elo tournament")
    ap.add_argument("--models", default="models/roco_policy_best.npz,models/roco_policy_team_best.npz")
    ap.add_argument("--team-file", default="models/team_best.json")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=4040)
    ap.add_argument("--db-path", default=None)
    ap.add_argument("--out", default="models/league_report.json")
    args = ap.parse_args(argv)

    from .env import RocoArenaEnv
    model_paths = [Path(x.strip()) for x in args.models.split(",") if x.strip()]
    if len(model_paths) < 2:
        raise SystemExit("need at least two models")
    policies = {str(p): NumpyMLPPolicy.load(p) for p in model_paths}
    team = None
    if args.team_file:
        doc = json.loads(Path(args.team_file).read_text(encoding="utf-8"))
        team = (doc.get("best") or {}).get("team") or doc.get("team")

    elo = {str(p): 1500.0 for p in model_paths}
    games = []
    for i, a in enumerate(model_paths):
        for j, b in enumerate(model_paths):
            if i >= j:
                continue
            # A plays as player, B as opponent; then swap roles for symmetry.
            for p1, p2 in ((a, b), (b, a)):
                env = RocoArenaEnv(
                    opponent="policy", opponent_policy=str(p2),
                    seed=args.seed + i * 100 + j * 10, team_pool_size=8,
                    db_path=args.db_path, reward_mode="sparse",
                    fixed_team_a=team, fixed_team_b=team,
                )
                try:
                    w, n = _play(env, policies[str(p1)], episodes=args.episodes,
                                 seed=args.seed + i * 1000 + j * 100)
                finally:
                    env.close()
                score_a = w / n if n else 0.0
                # Elo update (K=32)
                ea = 1.0 / (1.0 + 10 ** ((elo[str(p2)] - elo[str(p1)]) / 400.0))
                elo[str(p1)] += 32.0 * (score_a - ea)
                elo[str(p2)] -= 32.0 * (score_a - ea)
                rec = {"player": str(p1), "opponent": str(p2),
                       "wins": w, "games": n, "score": round(score_a, 4)}
                games.append(rec)
                print(f"{p1.name} vs {p2.name}: {w}/{n} ({score_a:.1%})")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "mode": "ranked-5001",
        "team_file": args.team_file,
        "seed": args.seed,
        "episodes_per_direction": args.episodes,
        "elo": {k: round(v, 2) for k, v in sorted(elo.items(), key=lambda kv: -kv[1])},
        "games": games,
    }
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
